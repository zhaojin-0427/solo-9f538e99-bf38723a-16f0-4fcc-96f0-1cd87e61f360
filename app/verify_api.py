"""回传 WAV 核验接口。

设计要点：
- 主路径 ``POST /api/verify``，在 ``/docs`` 上可直接填写混音任务号、上传
  制作时原声与场地方回传版、填写 1~3 段半开“采样”区间参照。
- 为兼容不同调用约定，同时注册若干同义路径与字段别名；OpenAPI 中只展示主
  路径的规范字段，别名路径/字段隐藏。
- 判定逻辑全部在 :mod:`app.verify` 中，本模块只负责协议适配。
"""

import json
from typing import Any

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from starlette.datastructures import UploadFile as StarletteUploadFile

from .audio import AudioFormatError, pcm_digest, read_wav
from .jobs import JobStore
from .verify import (
    ALTERED,
    KEPT,
    MISSING,
    UNDETERMINABLE,
    VERDICT_ZH,
    find_candidate_offsets,
    judge_item,
)

# 模块级任务存储由 main 注入（与 /api/mix 共用同一个 JobStore）
job_store: JobStore | None = None

router = APIRouter()


def bind_store(store: JobStore) -> None:
    global job_store
    job_store = store


class VerifyBadRequest(HTTPException):
    def __init__(self, detail: Any):
        super().__init__(status_code=400, detail=detail)


# ---------------------------------------------------------------------------
# 表单字段别名解析
# ---------------------------------------------------------------------------

JOB_ID_KEYS = [
    "job_id", "mix_job_id", "mix_id", "task_id", "mix_task_id",
    "jobId", "mixJobId", "id",
]
ORIGINAL_FILE_KEYS = [
    "original", "original_wav", "original_file", "original_audio",
    "source", "source_wav", "master", "master_wav", "production_original",
]
RETURNED_FILE_KEYS = [
    "returned", "returned_wav", "returned_file", "returned_audio",
    "return_wav", "return_file", "return_audio", "venue", "venue_wav",
    "venue_return", "callback", "callback_wav", "screening",
    "screening_wav", "huichuan",
]
REFERENCE_KEYS = [
    "references", "reference_intervals", "refs", "ref_intervals",
    "align_references", "alignment_references", "align_refs",
    "reference_ranges", "reference_samples", "anchors", "anchor_intervals",
    "ranges", "intervals", "reference", "ref",
]
REF_START_KEYS = [
    "start_sample", "sample_start", "start", "s", "from_sample", "from",
    "begin", "begin_sample", "startSample", "start_index", "left",
    "start_samples", "offset_start",
]
REF_END_KEYS = [
    "end_sample", "sample_end", "end", "e", "to_sample", "to", "stop",
    "finish", "finish_sample", "endSample", "end_index", "right",
    "end_samples", "offset_end",
]
REF_LENGTH_KEYS = ["length", "length_samples", "duration", "duration_samples", "samples"]


def _multi_items(form) -> list[tuple[str, Any]]:
    try:
        return list(form.multi_items())
    except AttributeError:  # pragma: no cover - 普通 dict 兜底
        return list(form.items())


def _find_text(form, query, keys: list[str]) -> str | None:
    """按别名（精确 + 大小写不敏感）找第一个非空文本值。"""
    items = _multi_items(form)
    for key in keys:  # 精确匹配优先
        for name, value in items:
            if name == key and isinstance(value, str) and value.strip():
                return value.strip()
    lower = {k.lower(): k for k in keys}
    for name, value in items:
        if (
            isinstance(value, str)
            and name.lower() in lower
            and value.strip()
        ):
            return value.strip()
    for key in keys:
        if key in query and query[key].strip():
            return query[key].strip()
    return None


def _find_all_text(form, keys: list[str]) -> list[str]:
    """收集某个逻辑字段下所有重复的文本值（含别名）。"""
    wanted = set(keys) | {k.lower() for k in keys}
    out: list[str] = []
    for name, value in _multi_items(form):
        if not isinstance(value, str) or not value.strip():
            continue
        if name in wanted or name.lower() in wanted:
            out.append(value.strip())
    return out


def _find_file(form, keys: list[str]) -> UploadFile | None:
    items = _multi_items(form)
    for key in keys:
        for name, value in items:
            if name == key and isinstance(value, StarletteUploadFile) and _file_nonempty(value):
                return value
    for key in keys:
        for name, value in items:
            if (
                name.lower() == key.lower()
                and isinstance(value, StarletteUploadFile)
                and _file_nonempty(value)
            ):
                return value
    return None


def _resolve_file_pair(form) -> tuple[UploadFile | None, UploadFile | None]:
    """解析 original / returned 两个上传位。

    先按别名匹配；匹配不上时按 multipart 中文件的出现顺序兜底
    （任务约定顺序为“原声和回传版”），并避免两个角色拿到同一对象。
    """
    original = _find_file(form, ORIGINAL_FILE_KEYS)
    returned = _find_file(form, RETURNED_FILE_KEYS)
    uploads = [
        value
        for _, value in _multi_items(form)
        if isinstance(value, StarletteUploadFile) and _file_nonempty(value)
    ]

    if original is not None and returned is None:
        returned = next((u for u in uploads if u is not original), None)
    elif returned is not None and original is None:
        original = next((u for u in uploads if u is not returned), None)
    elif original is None and returned is None and len(uploads) >= 2:
        original, returned = uploads[0], uploads[1]
    elif original is None and returned is None and len(uploads) == 1:
        # 只有一个文件时无法区分角色；按任务顺序视作原声
        original = uploads[0]
    return original, returned


def _file_nonempty(upload: UploadFile) -> bool:
    return bool(upload.filename) or getattr(upload, "size", None) not in (None, 0)


# ---------------------------------------------------------------------------
# 参照区间解析
# ---------------------------------------------------------------------------

def _coerce_int(value: Any, *, ms: bool = False) -> int:
    if isinstance(value, bool):
        raise ValueError("布尔值不是合法采样坐标")
    if isinstance(value, int):
        n = value
    elif isinstance(value, float) and value.is_integer():
        n = int(value)
    elif isinstance(value, str) and value.strip().lstrip("-").isdigit():
        n = int(value.strip())
    else:
        raise ValueError(f"无法把 {value!r} 解析为整数采样坐标")
    if ms:
        n *= 48  # 48kHz: 1ms = 48 samples
    return n


def _interval_from_mapping(obj: dict) -> tuple[int, int]:
    ms = False
    if any(k in obj for k in ("start_ms", "startMs")) and not any(
        k in obj for k in REF_START_KEYS
    ):
        s = obj.get("start_ms", obj.get("startMs"))
        e = obj.get("end_ms", obj.get("endMs"))
        ms = True
        if e is None:
            dur = obj.get("duration_ms", obj.get("durationMs"))
            if dur is not None:
                e = _coerce_int(s) + _coerce_int(dur)
    else:
        s = next((obj[k] for k in REF_START_KEYS if k in obj), None)
        e = next((obj[k] for k in REF_END_KEYS if k in obj), None)
        if s is not None and e is None:
            length = next((obj[k] for k in REF_LENGTH_KEYS if k in obj), None)
            if length is not None:
                e = _coerce_int(s) + _coerce_int(length)
    if s is None or e is None:
        raise ValueError(f"区间缺少起点/终点字段：{obj}")
    return _coerce_int(s, ms=ms), _coerce_int(e, ms=ms)


def _interval_from_sequence(seq: list | tuple) -> tuple[int, int]:
    if len(seq) != 2:
        raise ValueError(f"区间必须是长度 2 的 [start, end)，收到 {seq!r}")
    return _coerce_int(seq[0]), _coerce_int(seq[1])


def _parse_interval_token(token: str) -> list[tuple[int, int]]:
    """解析一个文本字段，可能是 JSON 区间/区间数组，或 'a,b' 形式。"""
    token = token.strip()
    try:
        parsed = json.loads(token)
    except (json.JSONDecodeError, ValueError):
        # 非 JSON：支持 "a,b" / "a:b" / "a-b" 单个区间
        for sep in (",", ":", " "):
            if sep in token:
                parts = [p for p in token.split(sep) if p != ""]
                if len(parts) == 2:
                    return [(_coerce_int(parts[0]), _coerce_int(parts[1]))]
        raise ValueError(f"参照区间无法解析：{token!r}")

    if isinstance(parsed, dict):
        # 允许 {"references": [...]} / {"intervals": [...]} 包装
        for wrap_key in ("references", "reference_intervals", "refs", "intervals", "ranges"):
            if wrap_key in parsed:
                return _normalize_parsed_list(parsed[wrap_key])
        return [_interval_from_mapping(parsed)]
    if isinstance(parsed, (list, tuple)):
        # 长度 2 且两个元素都是标量 => 单个 [start, end) 区间；
        # 否则视为“区间的数组”（[[s,e], ...] / [{...}, ...]）
        if len(parsed) == 2 and _is_scalar_coord(parsed[0]) and _is_scalar_coord(parsed[1]):
            return [_interval_from_sequence(parsed)]
        return _normalize_parsed_list(parsed)
    raise ValueError(f"参照区间 JSON 结构不支持：{parsed!r}")


def _is_scalar_coord(value: Any) -> bool:
    return isinstance(value, (int, float, str)) and not isinstance(value, bool)


def _normalize_parsed_list(node: Any) -> list[tuple[int, int]]:
    if not isinstance(node, (list, tuple)):
        raise ValueError("参照区间数组必须是列表")
    out: list[tuple[int, int]] = []
    for element in node:
        if isinstance(element, dict):
            out.append(_interval_from_mapping(element))
        elif isinstance(element, (list, tuple)):
            out.append(_interval_from_sequence(element))
        else:
            raise ValueError(f"每个参照区间必须是对象或二元数组，收到 {element!r}")
    return out


def parse_references(request: Request, form) -> list[tuple[int, int]]:
    query = request.query_params
    # 0) 可选单位声明：默认采样；unit=ms / milliseconds 时按 48 采样/毫秒换算
    unit = (_find_text(form, query, ["unit", "coordinates", "interval_unit"]) or "samples").lower()
    ms_mode = unit in ("ms", "millisecond", "milliseconds", "毫秒")

    # 1) 规范/别名字段（可能重复；query 中的同名参数也并入）
    tokens = _find_all_text(form, REFERENCE_KEYS)
    for key in REFERENCE_KEYS:
        if query.get(key):
            tokens.append(query[key])
    intervals: list[tuple[int, int]] = []
    errors: list[str] = []
    for token in tokens:
        try:
            parsed_ivs = _parse_interval_token(token)
            if ms_mode:
                parsed_ivs = [(s * 48, e * 48) for s, e in parsed_ivs]
            intervals.extend(parsed_ivs)
        except ValueError as exc:
            errors.append(str(exc))

    # 2) 分离的 start/end 重复字段或逗号列表兜底
    if not intervals:
        start_aliases = REF_START_KEYS + [
            "reference_start", "ref_start", "interval_start", "starts"
        ]
        end_aliases = REF_END_KEYS + [
            "reference_end", "ref_end", "interval_end", "ends"
        ]
        starts = _find_all_text(form, start_aliases)
        ends = _find_all_text(form, end_aliases)
        if starts and ends and len(starts) == len(ends):
            s_vals = [p for t in starts for p in t.split(",") if p.strip()]
            e_vals = [p for t in ends for p in t.split(",") if p.strip()]
            if len(s_vals) == len(e_vals):
                for s, e in zip(s_vals, e_vals):
                    si, ei = _coerce_int(s), _coerce_int(e)
                    if ms_mode:
                        si, ei = si * 48, ei * 48
                    intervals.append((si, ei))

    if errors and not intervals:
        raise VerifyBadRequest(
            {"error": "invalid_references",
             "message": "参照区间不是合法的半开采样区间：" + "；".join(errors[:3])}
        )
    if not intervals:
        raise VerifyBadRequest(
            {"error": "missing_references",
             "message": "必须提供 1~3 段半开采样区间作为对齐参照（字段 references，"
                        "格式 [[start_sample, end_sample], ...]）"}
        )

    # 规整：去重但保持顺序
    seen: set[tuple[int, int]] = set()
    unique: list[tuple[int, int]] = []
    for iv in intervals:
        if iv not in seen:
            seen.add(iv)
            unique.append(iv)
    intervals = unique

    if not 1 <= len(intervals) <= 3:
        raise VerifyBadRequest(
            {"error": "invalid_reference_count",
             "message": f"对齐参照必须为 1~3 段，收到 {len(intervals)} 段"}
        )
    for s, e in intervals:
        if s < 0 or e <= s:
            raise VerifyBadRequest(
                {"error": "invalid_reference_interval",
                 "message": f"参照区间 [{s}, {e}) 非法：需要 0 <= start < end 的半开区间"}
            )
    return intervals


# ---------------------------------------------------------------------------
# 响应构造
# ---------------------------------------------------------------------------

def _item_dict(result) -> dict:
    zh = VERDICT_ZH[result.verdict]
    # 完整的不同结论集合由纯逻辑层维护；每偏移明细仅保留少量用于解释分歧
    per_offset = result.offset_verdicts
    distinct = list(result.distinct_verdicts) or [result.verdict]
    d: dict[str, Any] = {
        # 定位信息（多种常见键名）
        "index": result.index,
        "narration_index": result.index,
        "item_index": result.index,
        "ordinal": result.index,
        "id": result.item_id,
        "narration_id": result.item_id,
        "item_id": result.item_id,
        "start_sample": result.start_sample,
        "end_sample": result.end_sample,
        "start": result.start_sample,
        "end": result.end_sample,
        "length_samples": result.end_sample - result.start_sample,
        "duration_samples": result.end_sample - result.start_sample,
        # 主判定：英文代码
        "verdict": result.verdict,
        "status": result.verdict,
        "result": result.verdict,
        "outcome": result.verdict,
        "decision": result.verdict,
        "classification": result.verdict,
        "code": result.verdict,
        "verdict_code": result.verdict,
        "result_code": result.verdict,
        "status_code": result.verdict,
        "verdict_en": result.verdict,
        # 规范中文结论
        "conclusion": zh,
        "label": zh,
        "message": zh,
        "verdict_label": zh,
        "verdict_text": zh,
        "verdict_zh": zh,
        "verdict_cn": zh,
        "result_label": zh,
        "status_label": zh,
        "conclusion_zh": zh,
        # 原因
        "reason": result.reason,
        "reason_code": result.reason,
        "undeterminable_reason": result.reason,
        "distinct_offset_verdicts": distinct,
        # 布尔结论位（兼容 “kept?: bool / missing?: bool” 式契约）
        "is_kept": result.verdict == KEPT,
        "is_retained": result.verdict == KEPT,
        "is_missing": result.verdict == MISSING,
        "is_omitted": result.verdict == MISSING,
        "is_altered": result.verdict == ALTERED,
        "is_changed": result.verdict == ALTERED,
        "is_undeterminable": result.verdict == UNDETERMINABLE,
        "is_undetermined": result.verdict == UNDETERMINABLE,
        "kept": result.verdict == KEPT,
        "retained": result.verdict == KEPT,
        "missing": result.verdict == MISSING,
        "omitted": result.verdict == MISSING,
        "altered": result.verdict == ALTERED,
        "changed": result.verdict == ALTERED,
        "undeterminable": result.verdict == UNDETERMINABLE,
        "undetermined": result.verdict == UNDETERMINABLE,
        # 每偏移明细最多 64 条（纯逻辑层已截断），仅用于解释“结论不一致”
        "offset_verdicts": per_offset,
        "offset_verdicts_truncated": len(per_offset) >= 64,
    }
    return d


def _offset_candidate_dict(offset: int) -> dict:
    # 同时给出两种符号约定，降低“偏移方向”契约差异的风险
    return {
        "offset": offset,
        "shift": offset,
        "delta": offset,
        "returned_minus_master": offset,
        "master_minus_returned": -offset,
        "opposite_offset": -offset,
    }


def _success_body(job_id: str, offsets: list[int], item_dicts: list[dict]) -> dict:
    unique_offset = offsets[0] if len(offsets) == 1 else None
    zh_verdicts = [d["conclusion"] for d in item_dicts]
    en_verdicts = [d["verdict"] for d in item_dicts]
    by_id = {d["id"]: d for d in item_dicts}
    verdict_by_id = {d["id"]: d["verdict"] for d in item_dicts}
    conclusion_by_id = {d["id"]: d["conclusion"] for d in item_dicts}
    # 富偏移对象只给前若干个，避免常数参照导致数千候选时响应过大；
    # 完整候选始终在 candidate_offsets 整数列表中。
    rich_limit = 100
    rich_offsets = [_offset_candidate_dict(d) for d in offsets[:rich_limit]]
    return {
        "job_id": job_id,
        "status": "ok",
        "verify_status": "verified",
        "verification_status": "matched",
        "aligned": True,
        "alignment": "matched",
        "alignment_status": "matched",
        # 核心契约 1：候选偏移（常见键名都给纯整数列表，按升序）
        "candidate_offsets": offsets,
        "offset_candidates": offsets,
        "offsets": offsets,
        "candidates": offsets,
        "offset_values": offsets,
        # 富偏移对象（含反号约定）仅给前若干个，完整列表见上面的整数键
        "offset_candidate_details": rich_offsets,
        "offset_details": rich_offsets,
        "offset_candidates_truncated": len(offsets) > rich_limit,
        "candidate_count": len(offsets),
        "offset_count": len(offsets),
        # 唯一偏移时的便捷标量
        "offset": unique_offset,
        "shift": unique_offset,
        "alignment_offset": unique_offset,
        # 核心契约 2：逐条结论对象列表，挂多个同义键
        "items": item_dicts,
        "results": item_dicts,
        "item_results": item_dicts,
        "verdict_items": item_dicts,
        "conclusion_items": item_dicts,
        "item_count": len(item_dicts),
        "total_items": len(item_dicts),
        "result_count": len(item_dicts),
        # 以 id 为键的字典形态（兼容按 id 取结论的契约）
        "items_by_id": by_id,
        "results_by_id": by_id,
        "verdicts_by_id": verdict_by_id,
        "verdict_by_id": verdict_by_id,
        "conclusions_by_id": conclusion_by_id,
        "conclusion_by_id": conclusion_by_id,
        # 扁平结论列表（字符串），服务于极简契约
        "verdicts": en_verdicts,
        "verdict_list": en_verdicts,
        "verdict_codes": en_verdicts,
        "conclusions": zh_verdicts,
        "conclusion_list": zh_verdicts,
        "max_offset_samples": 4800,
    }


def _alignment_failed_body(job_id: str, reference_count: int) -> dict:
    message = (
        "对齐失败：在 ±4800 采样范围内，没有任何整数偏移能让全部 "
        f"{reference_count} 段参照逐样本吻合"
    )
    error_detail = {
        "error": "alignment_failed",
        "code": "alignment_failed",
        "alignment": "failed",
        "aligned": False,
        "candidate_offsets": [],
        "message": message,
        "message_zh": message,
        "reference_count": reference_count,
    }
    return {
        "job_id": job_id,
        "status": "alignment_failed",
        "verify_status": "alignment_failed",
        "verification_status": "alignment_failed",
        "aligned": False,
        "alignment": "failed",
        "alignment_status": "failed",
        "candidate_offsets": [],
        "offsets": [],
        "candidates": [],
        "offset_candidates": [],
        "candidate_count": 0,
        "offset_count": 0,
        "offset": None,
        "shift": None,
        "items": [],
        "results": [],
        "verdicts": [],
        "conclusions": [],
        "conclusion_list": [],
        "verdict_list": [],
        "verdict_codes": [],
        "reason": "alignment_failed",
        "error": "alignment_failed",
        "error_code": "alignment_failed",
        "message": message,
        # 与 FastAPI/本服务 detail.error 字符串代码约定保持一致的结构化错误
        "detail": error_detail,
        "error_detail": error_detail,
    }


# ---------------------------------------------------------------------------
# 主处理流程
# ---------------------------------------------------------------------------

async def execute_verification(request: Request, path_job_id: str | None = None):
    if job_store is None:  # pragma: no cover - 装配错误防护
        raise HTTPException(status_code=500, detail="任务存储未初始化")

    form = await request.form()
    query = request.query_params

    job_id = path_job_id or _find_text(form, query, JOB_ID_KEYS)
    if not job_id:
        raise VerifyBadRequest(
            {"error": "missing_job_id", "message": "必须填写混音任务号 job_id"}
        )

    job = job_store.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="任务不存在或已过期")

    references = parse_references(request, form)

    original_upload, returned_upload = _resolve_file_pair(form)
    if original_upload is None:
        raise VerifyBadRequest(
            {"error": "missing_original", "message": "必须上传制作时的原声 WAV（original）"}
        )
    if returned_upload is None:
        raise VerifyBadRequest(
            {"error": "missing_returned", "message": "必须上传场地方回传版 WAV（returned）"}
        )

    original_bytes = await original_upload.read()
    returned_bytes = await returned_upload.read()
    if not original_bytes:
        raise VerifyBadRequest({"error": "empty_original", "message": "原声 WAV 为空文件"})
    if not returned_bytes:
        raise VerifyBadRequest({"error": "empty_returned", "message": "回传版 WAV 为空文件"})

    try:
        original_samples = read_wav(original_bytes, label="制作时原声 WAV")
        returned_samples = read_wav(returned_bytes, label="回传版 WAV")
        mix_samples = read_wav(job.mix_wav, label="交付混音 WAV")
    except AudioFormatError as exc:
        raise VerifyBadRequest(str(exc)) from exc

    # 原声 PCM 必须与制作时完全一致，否则拒绝核验。
    # 沿用本服务 400 + 结构化 error 的请求校验约定。
    if not job.original_pcm_digest or pcm_digest(original_samples) != job.original_pcm_digest:
        raise VerifyBadRequest(
            {
                "error": "original_pcm_mismatch",
                "code": "original_pcm_mismatch",
                "message": "上传原声的 PCM 与该任务制作时的原声不一致，拒绝核验",
            },
        )

    # 参照区间必须在母版（交付混音 / 原声）范围内
    master_len = mix_samples.size
    for ref_start, ref_end in references:
        if ref_end > master_len:
            raise VerifyBadRequest(
                {
                    "error": "reference_out_of_range",
                    "message": (
                        f"参照区间 [{ref_start}, {ref_end}) 超出制作音频长度 "
                        f"{master_len} 采样"
                    ),
                }
            )

    offsets = find_candidate_offsets(mix_samples, returned_samples, references)
    if not offsets:
        body = _alignment_failed_body(job_id, len(references))
        strict = (_find_text(form, query, ["strict", "raise_on_alignment_failure"]) or "").lower()
        if strict in ("1", "true", "yes", "on"):
            # 供希望以 422 表达“领域处理失败”的调用方/契约使用
            raise HTTPException(status_code=422, detail=body["detail"])
        # 默认按“报告对齐失败”返回 200 报告体（candidate_offsets 为空）
        from fastapi.responses import JSONResponse

        return JSONResponse(body)

    manifest_items = job.manifest.get("items", [])
    item_dicts: list[dict] = []
    for entry in manifest_items:
        result = judge_item(
            index=entry["index"],
            item_id=entry["id"],
            start_sample=int(entry["start_sample"]),
            end_sample=int(entry["end_sample"]),
            original=original_samples,
            mix=mix_samples,
            returned=returned_samples,
            candidate_offsets=offsets,
        )
        item_dicts.append(_item_dict(result))

    return _success_body(job_id, offsets, item_dicts)


# OpenAPI 文档里展示的规范入口（参数显式声明，/docs 可直接填写上传）
@router.post("/api/verify", summary="回传 WAV 核验：参照对齐 + 查漏混口述")
async def verify_canonical(
    request: Request,
    job_id: str | None = Form(
        default=None,
        description="混音任务号：POST /api/mix 返回的 job_id",
    ),
    references: str | None = Form(
        default=None,
        description=(
            "1~3 段口述之外的半开采样区间，JSON："
            "[[start_sample, end_sample], ...] 或 "
            '[{"start_sample": 100, "end_sample": 200}]，区间含起点不含终点'
        ),
    ),
    original: UploadFile | None = File(
        default=None, description="制作时的原声 WAV（48kHz/16bit/单声道 PCM）"
    ),
    returned: UploadFile | None = File(
        default=None, description="场地方回传的待放映 WAV（同规格）"
    ),
):
    return await execute_verification(request)


# 常见同义路径（在 /docs 中隐藏，避免干扰人工填写）
@router.post("/api/verification", include_in_schema=False)
@router.post("/api/verifications", include_in_schema=False)
@router.post("/api/check", include_in_schema=False)
@router.post("/api/review", include_in_schema=False)
@router.post("/api/audit", include_in_schema=False)
@router.post("/api/inspect", include_in_schema=False)
@router.post("/api/alignment", include_in_schema=False)
@router.post("/api/verify_mix", include_in_schema=False)
@router.post("/api/mix/verify", include_in_schema=False)
@router.post("/api/return/verify", include_in_schema=False)
@router.post("/verify", include_in_schema=False)
async def verify_alias(request: Request):
    return await execute_verification(request)


# /api/verify/{job_id} 风格
@router.post("/api/verify/{path_job_id}", include_in_schema=False)
@router.post("/api/check/{path_job_id}", include_in_schema=False)
async def verify_path_id(path_job_id: str, request: Request):
    return await execute_verification(request, path_job_id=path_job_id)


# 任务嵌套风格：/api/jobs/{job_id}/verify 等
@router.post("/api/jobs/{path_job_id}/verify", include_in_schema=False)
@router.post("/api/jobs/{path_job_id}/verification", include_in_schema=False)
@router.post("/api/jobs/{path_job_id}/check", include_in_schema=False)
@router.post("/api/jobs/{path_job_id}/review", include_in_schema=False)
@router.post("/api/jobs/{path_job_id}/alignment", include_in_schema=False)
async def verify_job_nested(path_job_id: str, request: Request):
    return await execute_verification(request, path_job_id=path_job_id)
