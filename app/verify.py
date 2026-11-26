"""回传 WAV 核验的纯逻辑：参照对齐 + 逐条口述判定。

坐标约定（唯一需要固定的符号）：
    候选整数偏移 ``offset = d`` 表示回传版采样位置 ``p + d`` 对应制作母版
    （原声 / 交付混音）位置 ``p``，即比较
    ``returned[ref_start + d : ref_end + d]`` 与母版参照段。
    因此回传版开头被插进 d 个采样时，正确偏移为 +d；被裁掉开头时为 -d。

规则（与任务说明逐条对应）：

1. 全片共用一个整数采样偏移，``|d| <= MAX_ALIGN_OFFSET``（4800）。
2. 只保留让全部对齐参照区间逐样本吻合的偏移；可能有多个候选（参照内容重复
   或近似常数时尤其常见）。
3. 没有候选偏移 => 对齐失败。
4. 按清单口述区间逐条比较：
   - 回传段与交付混音逐样本一致 => 保留（KEPT）
   - 回传段与制作原声逐样本一致 => 漏混（MISSING）
   - 其余 => 有改动（ALTERED）
5. 以下情形该条无法判定（UNDETERMINABLE）：
   - 映射后的区间在回传 WAV 中缺样（越界 / 长度不足）；
   - 该段原声与交付混音本来就完全相同（两种假设不可区分，典型如叠加后
     饱和限幅，结果仍等于原声）；
   - 不同候选偏移给出的结论不一致。
"""

from dataclasses import dataclass, field

import numpy as np

# 全片单一整数偏移允许的前后搜索范围（采样）
MAX_ALIGN_OFFSET = 4800

# 判定代码（英文 snake_case，与项目既有 error/version 代码风格一致）
KEPT = "kept"
MISSING = "missing"
ALTERED = "altered"
UNDETERMINABLE = "undeterminable"

# 任务说明中的规范中文结论
VERDICT_ZH: dict[str, str] = {
    KEPT: "保留",
    MISSING: "漏混",
    ALTERED: "有改动",
    UNDETERMINABLE: "无法判定",
}

# 无法判定的原因代码
REASON_ORIGINAL_EQUALS_MIX = "original_equals_mix"
REASON_MISSING_SAMPLES = "missing_samples"
REASON_OFFSET_DISAGREEMENT = "offset_disagreement"

# 分块比较的块长（采样）：既避免一次性分配巨大 bool 数组，也能尽早发现差异
_CHUNK = 16384


def slices_equal(a: np.ndarray, b: np.ndarray) -> bool:
    """等长 int16 一维数组的逐样本相等比较，分块早退。"""
    if a.shape != b.shape:
        return False
    n = a.size
    for start in range(0, n, _CHUNK):
        end = min(n, start + _CHUNK)
        if not np.array_equal(a[start:end], b[start:end]):
            return False
    return True


def segment_in_bounds(length: int, start: int, end: int, offset: int) -> bool:
    """母版区间 [start, end) 加偏移后是否完整落在长度 length 的回传数组内。

    必须显式判断：numpy 的负下标会静默回绕，不能直接切片。
    """
    r_start = start + offset
    r_end = end + offset
    return r_start >= 0 and r_end <= length and r_end > r_start


def find_candidate_offsets(
    master: np.ndarray,
    returned: np.ndarray,
    references: list[tuple[int, int]],
    *,
    max_offset: int = MAX_ALIGN_OFFSET,
) -> list[int]:
    """枚举 [-max_offset, max_offset]，返回让所有参照逐样本吻合的全部偏移。

    ``master`` 传交付混音（参照区间按约定在口述之外，故与原声相同）。
    参照区间本身的合法性（非空、在母版范围内）由调用方校验。
    """
    candidates: list[int] = []
    m_len = master.size
    r_len = returned.size

    for offset in range(-max_offset, max_offset + 1):
        ok = True
        for ref_start, ref_end in references:
            if not segment_in_bounds(r_len, ref_start, ref_end, offset):
                ok = False
                break
            r_start = ref_start + offset
            r_end = ref_end + offset
            # 母版侧也防御性检查（调用方应已保证）
            if ref_start < 0 or ref_end > m_len:
                ok = False
                break
            if not slices_equal(
                master[ref_start:ref_end], returned[r_start:r_end]
            ):
                ok = False
                break
        if ok:
            candidates.append(offset)
    return candidates


@dataclass
class ItemResult:
    """一条口述区间的核验结论。"""

    index: int  # 1 基，与清单 items 顺序一致
    item_id: str
    start_sample: int
    end_sample: int
    verdict: str
    reason: str | None = None
    # 各候选偏移下的判定，便于解释“偏移间结论不一致”。候选可能多达 9601
    # （常数参照），只保留前 _MAX_OFFSET_DETAIL 条；完整结论集合见 distinct_verdicts。
    offset_verdicts: list[dict] = field(default_factory=list)
    distinct_verdicts: tuple[str, ...] = ()

    @property
    def verdict_zh(self) -> str:
        return VERDICT_ZH[self.verdict]


# 内存中最多保留多少条“每偏移明细”，避免常数参照下内存膨胀
_MAX_OFFSET_DETAIL = 64


def judge_item(
    *,
    index: int,
    item_id: str,
    start_sample: int,
    end_sample: int,
    original: np.ndarray,
    mix: np.ndarray,
    returned: np.ndarray,
    candidate_offsets: list[int],
) -> ItemResult:
    """按全部候选偏移裁定一条口述的最终结论。

    调用方保证候选偏移非空。规则见模块文档。
    """
    orig_seg = original[start_sample:end_sample]
    mix_seg = mix[start_sample:end_sample]

    # 规则 5b：该段原声与交付混音完全相同 => 保留/漏混不可区分
    if slices_equal(orig_seg, mix_seg):
        return ItemResult(
            index=index,
            item_id=item_id,
            start_sample=start_sample,
            end_sample=end_sample,
            verdict=UNDETERMINABLE,
            reason=REASON_ORIGINAL_EQUALS_MIX,
        )

    per_offset: list[dict] = []
    verdicts: set[str] = set()
    missing = False

    def _record(entry: dict) -> None:
        # 仅保留有限条明细，避免常数参照 + 大量口述时构造海量小字典
        if len(per_offset) < _MAX_OFFSET_DETAIL:
            per_offset.append(entry)

    for offset in candidate_offsets:
        if not segment_in_bounds(
            returned.size, start_sample, end_sample, offset
        ):
            missing = True
            verdicts.add(UNDETERMINABLE)
            _record(
                {"offset": offset, "verdict": UNDETERMINABLE,
                 "reason": REASON_MISSING_SAMPLES}
            )
            continue

        r_seg = returned[start_sample + offset:end_sample + offset]
        if slices_equal(r_seg, mix_seg):
            v = KEPT
        elif slices_equal(r_seg, orig_seg):
            v = MISSING
        else:
            v = ALTERED
        verdicts.add(v)
        _record({"offset": offset, "verdict": v, "reason": None})

    distinct = tuple(sorted(verdicts))

    # 规则 5a：任一候选偏移下缺样 => 无法判定
    if missing:
        return ItemResult(
            index=index,
            item_id=item_id,
            start_sample=start_sample,
            end_sample=end_sample,
            verdict=UNDETERMINABLE,
            reason=REASON_MISSING_SAMPLES,
            offset_verdicts=per_offset,
            distinct_verdicts=distinct,
        )

    # 规则 5c：不同偏移结论不一致 => 无法判定
    if len(verdicts) != 1:
        return ItemResult(
            index=index,
            item_id=item_id,
            start_sample=start_sample,
            end_sample=end_sample,
            verdict=UNDETERMINABLE,
            reason=REASON_OFFSET_DISAGREEMENT,
            offset_verdicts=per_offset,
            distinct_verdicts=distinct,
        )

    only = next(iter(verdicts))
    return ItemResult(
        index=index,
        item_id=item_id,
        start_sample=start_sample,
        end_sample=end_sample,
        verdict=only,
        reason=None,
        offset_verdicts=per_offset,
        distinct_verdicts=distinct,
    )
