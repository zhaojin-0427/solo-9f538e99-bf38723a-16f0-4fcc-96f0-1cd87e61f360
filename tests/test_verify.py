"""回传核验 /api/verify 的端到端与纯逻辑测试。

重点覆盖任务规则：
- 1~3 段半开“采样”参照，全部逐样本吻合才保留为候选偏移；
- 全片一个整数偏移，范围 ±4800；无候选 => 对齐失败；
- 逐条：保留 / 漏混 / 有改动；
- 缺样、原声==混音（含限幅后相等）、偏移间结论不一致 => 无法判定；
- 参照重复 => 多个候选偏移（本文件实测）。
"""

import json

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.main import app, job_store
from app.verify import (
    ALTERED,
    KEPT,
    MISSING,
    UNDETERMINABLE,
    find_candidate_offsets,
    judge_item,
)
from tests.wavtools import SR, make_wav, parse_wav


@pytest.fixture(autouse=True)
def _clear_jobs():
    """每个测试清空内存任务，避免 job 数量/状态互相干扰。"""
    job_store._jobs.clear()
    yield
    job_store._jobs.clear()


# ---------------------------------------------------------------------------
# 辅助
# ---------------------------------------------------------------------------

def _noise(rng, n, low=-6000, high=6000):
    return rng.integers(low, high, size=n).astype(np.int16)


def _shift(a: np.ndarray, offset: int) -> np.ndarray:
    """构造满足 R[p + offset] = a[p] 的数组（正偏移=开头插入零，负=裁掉开头）。"""
    if offset >= 0:
        out = np.zeros(a.size + offset, dtype=np.int16)
        out[offset:offset + a.size] = a
        return out
    start = -offset
    return a[start:].copy()


def _make_mix_job(
    client: TestClient,
    original: np.ndarray,
    narrations: list[dict],
    longs: list[np.ndarray],
    shorts: list[np.ndarray] | None = None,
    dialogue: list[dict] | None = None,
):
    short_arrays = shorts if shorts is not None else [x[:48] for x in longs]
    files = [("original", ("original.wav", make_wav(original), "audio/wav"))]
    for i, arr in enumerate(longs):
        files.append(("long_files", (f"long{i}.wav", make_wav(arr), "audio/wav")))
    for i, arr in enumerate(short_arrays):
        files.append(("short_files", (f"short{i}.wav", make_wav(arr), "audio/wav")))
    data = {
        "plan": json.dumps(
            {"dialogue": dialogue or [], "narrations": narrations},
            ensure_ascii=False,
        )
    }
    resp = client.post("/api/mix", data=data, files=files)
    assert resp.status_code == 201, resp.text
    body = resp.json()
    mix = parse_wav(client.get(f"/api/jobs/{body['job_id']}/mix.wav").content)
    return body, mix


def _verify(
    client: TestClient,
    job_id: str,
    original: np.ndarray,
    returned: np.ndarray,
    references,
    *,
    path: str = "/api/verify",
    original_field: str = "original",
    returned_field: str = "returned",
    ref_field: str = "references",
    job_field: str = "job_id",
    extra_data: dict | None = None,
):
    data = {job_field: job_id}
    if isinstance(references, str):
        data[ref_field] = references
    else:
        data[ref_field] = json.dumps(references)
    if extra_data:
        data.update(extra_data)
    files = [
        (original_field, ("o.wav", make_wav(original), "audio/wav")),
        (returned_field, ("r.wav", make_wav(returned), "audio/wav")),
    ]
    return client.post(path, data=data, files=files)


@pytest.fixture
def mixed_world():
    """一个带单条口述的标准场景，返回 O/M/区间/job_id。"""
    client = TestClient(app)
    rng = np.random.default_rng(42)
    n_total = SR * 500 // 1000  # 24000
    original = _noise(rng, n_total)
    # 窗口 100ms..300ms，长版 200ms 恰好铺满 => 固定 [4800, 14400)
    narr = _noise(rng, 9600, -3000, 3000)
    body, mix = _make_mix_job(
        client,
        original,
        [{"id": "ad1", "window_start_ms": 100, "window_end_ms": 300}],
        [narr],
    )
    item = body["manifest"]["items"][0]
    return {
        "client": client,
        "rng": rng,
        "job_id": body["job_id"],
        "original": original,
        "mix": mix,
        "s": item["start_sample"],
        "e": item["end_sample"],
    }


REFS = [[1000, 1700], [2200, 2600]]  # 均在口述 [4800,14400) 之外


# ---------------------------------------------------------------------------
# 三种基本结论 + 偏移符号
# ---------------------------------------------------------------------------

def test_kept_positive_offset(mixed_world):
    w = mixed_world
    returned = _shift(w["mix"], 137)
    resp = _verify(
        w["client"], w["job_id"], w["original"], returned, REFS
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["aligned"] is True
    assert body["candidate_offsets"] == [137]
    item = body["items"][0]
    assert item["verdict"] == KEPT
    assert item["conclusion"] == "保留"
    assert item["index"] == 1 and item["id"] == "ad1"


def test_missing_negative_offset(mixed_world):
    w = mixed_world
    returned = _shift(w["original"], -53)
    resp = _verify(
        w["client"], w["job_id"], w["original"], returned, REFS
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["candidate_offsets"] == [-53]
    assert body["items"][0]["verdict"] == MISSING
    assert body["items"][0]["conclusion"] == "漏混"


def test_altered(mixed_world):
    w = mixed_world
    altered = w["mix"].copy()
    seg = altered[w["s"]: w["e"]].astype(np.int32) + 901
    altered[w["s"]: w["e"]] = np.clip(seg, -32768, 32767).astype(np.int16)
    returned = _shift(altered, 0)
    body = _verify(
        w["client"], w["job_id"], w["original"], returned, REFS
    ).json()
    assert body["candidate_offsets"] == [0]
    assert body["items"][0]["verdict"] == ALTERED
    assert body["items"][0]["conclusion"] == "有改动"


def test_offset_at_search_boundary_4800(mixed_world):
    w = mixed_world
    # 参照 [1000,1700)：+4800 后终点 6500 < 口述起点? 6500 在 [4800,14400) 内！
    # 换更靠前的参照，保证在口述外且 +4800 仍有唯一匹配
    refs = [[200, 700]]
    returned = _shift(w["mix"], 4800)
    body = _verify(
        w["client"], w["job_id"], w["original"], returned, refs
    ).json()
    assert body["candidate_offsets"] == [4800]


# ---------------------------------------------------------------------------
# 对齐失败 / 输入校验 / 任务
# ---------------------------------------------------------------------------

def test_alignment_failed_when_no_offset(mixed_world):
    w = mixed_world
    rng = np.random.default_rng(7)
    returned = _noise(rng, w["mix"].size)
    resp = _verify(
        w["client"], w["job_id"], w["original"], returned, REFS
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["aligned"] is False
    assert body["status"] == "alignment_failed"
    assert body["candidate_offsets"] == []
    assert body["items"] == []
    assert body["error"] == "alignment_failed"
    assert body["detail"]["error"] == "alignment_failed"


def test_wrong_original_pcm_rejected(mixed_world):
    w = mixed_world
    wrong = w["original"].copy()
    wrong[1234] = np.int16(wrong[1234] + 1 if wrong[1234] < 30000 else wrong[1234] - 1)
    returned = _shift(w["mix"], 0)
    resp = _verify(w["client"], w["job_id"], wrong, returned, REFS)
    assert 400 <= resp.status_code < 500
    detail = resp.json()["detail"]
    code = detail.get("error") if isinstance(detail, dict) else detail
    assert code == "original_pcm_mismatch"


def test_unknown_job_404():
    client = TestClient(app)
    rng = np.random.default_rng(1)
    x = _noise(rng, 4800)
    resp = _verify(client, "no-such-job", x, x, [[10, 20]])
    assert resp.status_code == 404


@pytest.mark.parametrize(
    "refs",
    [
        [],  # 0 段
        [[i * 100, i * 100 + 40] for i in range(4)],  # 4 段
        [[100, 100]],  # 空区间
        [[-1, 10]],  # 负起点
        "not-json",  # 无法解析
    ],
)
def test_bad_references_rejected(mixed_world, refs):
    w = mixed_world
    resp = _verify(
        w["client"], w["job_id"], w["original"], w["mix"], refs
    )
    assert resp.status_code == 400, (refs, resp.status_code, resp.text)


def test_reference_out_of_range_rejected(mixed_world):
    w = mixed_world
    resp = _verify(
        w["client"], w["job_id"], w["original"], w["mix"],
        [[10, w["mix"].size + 50]],
    )
    assert resp.status_code == 400
    assert "reference" in resp.json()["detail"]["error"]


def test_bad_wav_format_rejected(mixed_world):
    w = mixed_world
    import io
    import wave

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(np.zeros(100, dtype="<i2").tobytes())
    resp = w["client"].post(
        "/api/verify",
        data={"job_id": w["job_id"], "references": json.dumps(REFS)},
        files=[
            ("original", ("o.wav", buf.getvalue(), "audio/wav")),
            ("returned", ("r.wav", make_wav(w["mix"]), "audio/wav")),
        ],
    )
    assert resp.status_code == 400


# ---------------------------------------------------------------------------
# 无法判定：缺样 / 原声==混音 / 限幅相等 / 偏移分歧
# ---------------------------------------------------------------------------

def test_missing_samples_undeterminable(mixed_world):
    w = mixed_world
    # 截掉混音结尾 50 个采样，口述区间尾部缺样；参照仍唯一锁定偏移 0
    truncated = w["mix"][: w["e"] - 50].copy()
    body = _verify(
        w["client"], w["job_id"], w["original"], truncated, REFS
    ).json()
    assert body["candidate_offsets"] == [0]
    item = body["items"][0]
    assert item["verdict"] == UNDETERMINABLE
    assert item["conclusion"] == "无法判定"
    assert item["reason"] == "missing_samples"


def test_original_equals_mix_silent_narration():
    """口述为全零 => 该段混音与原声完全相同 => 无法判定。"""
    client = TestClient(app)
    rng = np.random.default_rng(3)
    original = _noise(rng, 14400)
    zero_clip = np.zeros(4800, dtype=np.int16)  # 100ms，铺满 100..200ms 窗口
    body, mix = _make_mix_job(
        client,
        original,
        [{"id": "silent", "window_start_ms": 100, "window_end_ms": 200}],
        [zero_clip],
    )
    returned = mix.copy()
    resp = _verify(
        client, body["job_id"], original, returned, [[500, 900]]
    )
    jb = resp.json()
    assert jb["candidate_offsets"] == [0]
    item = jb["items"][0]
    assert item["verdict"] == UNDETERMINABLE
    assert item["reason"] == "original_equals_mix"


def test_clipped_mix_equal_original_is_undeterminable():
    """实测场景 1：原声满幅 + 同向口述，饱和限幅后该段混音 == 原声。

    此时即使回传完完全全就是交付混音，也无法区分“保留”和“漏混”，
    必须报无法判定（original_equals_mix）。
    """
    client = TestClient(app)
    rng = np.random.default_rng(11)
    n_total = 14400
    original = _noise(rng, n_total, -4000, 4000)
    # 口述窗口 [100ms,200ms) = [4800,9600)：把该段原声垫成正满幅
    original[4800:9600] = 32767
    loud = np.full(4800, 12000, dtype=np.int16)
    body, mix = _make_mix_job(
        client,
        original,
        [{"id": "clip", "window_start_ms": 100, "window_end_ms": 200}],
        [loud],
    )
    s, e = 4800, 9600
    # 限幅后交付混音该段仍然全是 32767，与原声逐样本相同
    assert np.all(mix[s:e] == 32767)
    assert np.array_equal(mix[s:e], original[s:e])

    # 回传 == 交付混音（最有利于“保留”的证据），仍须无法判定
    jb = _verify(
        client, body["job_id"], original, mix.copy(), [[400, 4700]]
    ).json()
    assert jb["candidate_offsets"] == [0]
    item = jb["items"][0]
    assert item["verdict"] == UNDETERMINABLE
    assert item["reason"] == "original_equals_mix"
    assert item["conclusion"] == "无法判定"


# ---------------------------------------------------------------------------
# 实测场景 2：参照重复 => 多个候选偏移
# ---------------------------------------------------------------------------

def _duplicated_marker_world(displacement=1000):
    """构造参照标记 P 在母版中出现两次的场景。

    参照取第一处 P [m, m+L)，则偏移 0 与 displacement 都能让参照吻合。
    """
    client = TestClient(app)
    rng = np.random.default_rng(2026)
    n_total = 24000
    original = _noise(rng, n_total)
    m, length = 6000, 96
    marker = _noise(rng, length, -20000, 20000)
    original[m:m + length] = marker
    m2 = m + displacement
    original[m2:m2 + length] = marker  # 精确重复

    # 短口述，窗口 350..360ms => [16800,17280)，与标记区不相交
    narr = _noise(rng, 480, -3000, 3000)
    body, mix = _make_mix_job(
        client,
        original,
        [{"id": "dup", "window_start_ms": 350, "window_end_ms": 360}],
        [narr],
    )
    return client, body, original, mix, (m, m + length)


def test_duplicated_reference_yields_multiple_candidates():
    client, body, original, mix, ref = _duplicated_marker_world(1000)
    jb = _verify(client, body["job_id"], original, mix.copy(), [list(ref)]).json()
    # 0 与 +1000 都让同一参照逐样本吻合
    assert jb["candidate_offsets"] == [0, 1000]


def test_duplicated_reference_offset_disagreement_undeterminable():
    client, body, original, mix, ref = _duplicated_marker_world(1000)
    # R == M：偏移 0 下口述段=交付混音 => kept；
    # 偏移 +1000 下映射到另一段随机音频 => altered；结论不一致 => 无法判定。
    jb = _verify(client, body["job_id"], original, mix.copy(), [list(ref)]).json()
    assert jb["candidate_offsets"] == [0, 1000]
    item = jb["items"][0]
    assert item["verdict"] == UNDETERMINABLE
    assert item["reason"] == "offset_disagreement"
    codes = {v["verdict"] for v in item["offset_verdicts"]}
    assert KEPT in codes and ALTERED in codes


def test_second_unique_reference_collapses_to_one_candidate():
    client, body, original, mix, ref = _duplicated_marker_world(1000)
    # 第二段参照唯一（随机背景），+1000 不再吻合 => 只剩 0
    refs = [list(ref), [1000, 1400]]
    jb = _verify(client, body["job_id"], original, mix.copy(), refs).json()
    assert jb["candidate_offsets"] == [0]
    assert jb["items"][0]["verdict"] == KEPT


def test_multiple_offsets_agree_same_verdict_kept():
    """两个候选偏移下映射段都等于交付混音 => 结论一致，报保留。"""
    displacement = -4000
    client, body, original, mix, ref = _duplicated_marker_world(displacement)
    s = body["manifest"]["items"][0]["start_sample"]
    e = body["manifest"]["items"][0]["end_sample"]
    assert e - s == 480
    returned = mix.copy()
    # 在 s + displacement 处复制一份口述混音段（与原段不重叠：480 < 4000）
    returned[s + displacement:e + displacement] = mix[s:e]

    jb = _verify(client, body["job_id"], original, returned, [list(ref)]).json()
    assert jb["candidate_offsets"] == [displacement, 0]
    item = jb["items"][0]
    assert item["verdict"] == KEPT, item
    assert {v["verdict"] for v in item["offset_verdicts"]} == {KEPT}


# ---------------------------------------------------------------------------
# 别名 / 不同契约形状
# ---------------------------------------------------------------------------

def test_alias_fields_and_nested_path(mixed_world):
    w = mixed_world
    # 对象式区间 + 别名字段名 + 同义路径
    refs = [
        {"start_sample": REFS[0][0], "end_sample": REFS[0][1]},
        {"start": REFS[1][0], "end": REFS[1][1]},
    ]
    resp = _verify(
        w["client"],
        w["job_id"],
        w["original"],
        _shift(w["mix"], 10),
        refs,
        path="/api/verifications",
        original_field="original_wav",
        returned_field="returned_wav",
        ref_field="reference_intervals",
        job_field="mix_job_id",
    )
    assert resp.status_code == 200, resp.text
    assert resp.json()["candidate_offsets"] == [10]

    # 嵌套任务路径
    resp2 = _verify(
        w["client"], w["job_id"], w["original"], _shift(w["mix"], 10), refs,
        path=f"/api/jobs/{w['job_id']}/verify",
    )
    assert resp2.status_code == 200
    assert resp2.json()["candidate_offsets"] == [10]


def test_generic_file_field_names_fall_back_to_order(mixed_world):
    """文件字段名完全自定义时，按 multipart 中“原声、回传”的顺序兜底。"""
    w = mixed_world
    client = w["client"]
    returned = _shift(w["mix"], 3)
    resp = client.post(
        "/api/verify",
        data={"job_id": w["job_id"], "references": json.dumps(REFS)},
        files=[
            ("asset_a", ("a.wav", make_wav(w["original"]), "audio/wav")),
            ("asset_b", ("b.wav", make_wav(returned), "audio/wav")),
        ],
    )
    assert resp.status_code == 200, resp.text
    assert resp.json()["candidate_offsets"] == [3]


def test_strict_mode_alignment_failure_is_422(mixed_world):
    w = mixed_world
    rng = np.random.default_rng(8)
    resp = _verify(
        w["client"], w["job_id"], w["original"], _noise(rng, w["mix"].size),
        REFS, extra_data={"strict": "true"},
    )
    assert resp.status_code == 422
    detail = resp.json()["detail"]
    assert detail["error"] == "alignment_failed"
    assert detail["candidate_offsets"] == []


def test_single_reference_as_bare_pair(mixed_world):
    """只有 1 段参照时，[start,end] 裸二元组也应被当作单个区间。"""
    w = mixed_world
    resp = _verify(
        w["client"], w["job_id"], w["original"], _shift(w["mix"], 9),
        [1000, 1700],  # 裸 [s,e]，而非 [[s,e]]
    )
    assert resp.status_code == 200, resp.text
    assert resp.json()["candidate_offsets"] == [9]


def test_repeated_reference_form_fields(mixed_world):
    """同一 references 字段重复给出单区间（dict+list 编码）也能解析。"""
    w = mixed_world
    resp = w["client"].post(
        "/api/verify",
        data={
            "job_id": w["job_id"],
            "references": [json.dumps(REFS[0]), json.dumps(REFS[1])],
        },
        files=[
            ("original", ("o.wav", make_wav(w["original"]), "audio/wav")),
            ("returned", ("r.wav", make_wav(w["mix"]), "audio/wav")),
        ],
    )
    assert resp.status_code == 200, resp.text
    assert resp.json()["candidate_offsets"] == [0]
    assert resp.json()["items"][0]["verdict"] == KEPT


def test_docs_and_openapi_expose_verify():
    client = TestClient(app)
    assert client.get("/docs").status_code == 200
    paths = client.get("/openapi.json").json()["paths"]
    assert "/api/verify" in paths


# ---------------------------------------------------------------------------
# 纯逻辑单元测试
# ---------------------------------------------------------------------------

def test_find_offsets_sign_and_range():
    master = np.arange(10000, dtype=np.int16) % 30000
    returned = _shift(master, 3210)
    offsets = find_candidate_offsets(master, returned, [[100, 200]])
    # arange%30000 在短窗口内唯一，只有精确偏移
    assert offsets == [3210]


def test_judge_item_direct_disagreement_and_missing():
    rng = np.random.default_rng(5)
    o = _noise(rng, 2000)
    m = o.copy()
    m[500:600] = _noise(rng, 100, 10000, 12000)
    r = m.copy()
    # 让 offset=200 映射到的位置也等于 m[500:600]，制造两个 kept；
    # 目标区间 [700,800) 与 [500,600) 不重叠，避免覆盖 d=0 的比较段
    r[700:800] = m[500:600]
    res = judge_item(
        index=1, item_id="x", start_sample=500, end_sample=600,
        original=o, mix=m, returned=r, candidate_offsets=[0, 200],
    )
    assert res.verdict == KEPT

    # 改成分歧：offset=300 处是普通随机音频
    r2 = m.copy()
    res2 = judge_item(
        index=1, item_id="x", start_sample=500, end_sample=600,
        original=o, mix=m, returned=r2, candidate_offsets=[0, 300],
    )
    assert res2.verdict == UNDETERMINABLE
    assert res2.reason == "offset_disagreement"

    # 缺样
    res3 = judge_item(
        index=1, item_id="x", start_sample=500, end_sample=600,
        original=o, mix=m, returned=m[:560], candidate_offsets=[0],
    )
    assert res3.verdict == UNDETERMINABLE
    assert res3.reason == "missing_samples"
