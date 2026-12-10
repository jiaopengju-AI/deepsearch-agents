"""Small synthetic corpus with explicit cross-document dependencies."""

from itertools import pairwise

from app.rag.types import Chunk

# Task description, opaque policy key, requested field, answer, confusable value.
RECORDS = (
    ("冷链运输温度回传中断", "QF-731", "首报时限", "35 分钟", "50 分钟"),
    ("夜班自提柜无法开门", "LT-286", "首报时限", "20 分钟", "45 分钟"),
    ("直播带货退券账单不符", "MC-459", "复核期限", "3 个工作日", "5 个工作日"),
    ("跨境订单缺少清关回执", "VR-562", "复核期限", "2 个工作日", "4 个工作日"),
    ("仓库照明分区反复跳闸", "JP-843", "归档期限", "6 个工作日", "8 个工作日"),
    ("供应商报价单签章模糊", "BZ-194", "归档期限", "9 个工作日", "12 个工作日"),
    ("公益活动志愿者排班冲突", "XD-327", "改派窗口", "18 小时", "24 小时"),
    ("连锁门店周末临时闭店", "GN-675", "改派窗口", "12 小时", "16 小时"),
)


def build_fixture():
    chunks = []
    cases = []

    def add(key, kind, text):
        doc = f"{key}-{kind}"
        chunks.append(Chunk(doc, doc, text, dict(title=doc, page=1)))
        return doc

    for subject, key, field, value, old_value in RECORDS:
        anchor = add(
            key, "流程映射", f"当前流程登记：{subject}。审批附件的现行编号为 {key}。"
        )
        target = add(key, "生效条款", f"生效审批附件 {key}。{field}为 {value}。")
        add(
            key,
            "已废止条款",
            f"历史审批附件 {key}，现已废止。旧版{field}为 {old_value}。",
        )
        add(key, "沟通备忘", f"主题：{subject}。请提交工单并附上现场记录，等待复核。")
        add(
            key,
            "培训案例",
            f"{subject}培训案例。演练约定的{field}为 {old_value}，仅供培训。",
        )
        # Near-topic records use the same field name but describe other scopes.
        for scope, detail in (
            ("外包试点", "仅适用于外包试点，不适用于正式工单"),
            ("上一年度", "上一年度到期，当前不适用"),
            ("征求意见", "尚在征求意见，未经批准"),
            ("异常专项", "仅适用于已经启动专项响应的工单"),
        ):
            add(
                key,
                scope,
                f"{subject}处理记录。{scope}情况：{field}为 {old_value}。{detail}。",
            )
        cases.append(
            dict(
                id=f"bridge-{key}",
                track="bridge",
                query=f"{subject}要按现行审批附件办理，{field}是多少？",
                evidence=[anchor, target],
                answer=value,
                bridge_key=key,
                field=field,
            )
        )
        cases.append(
            dict(
                id=f"direct-{key}",
                track="direct",
                query=f"生效审批附件 {key} 中的{field}是多少？",
                evidence=[target],
                answer=value,
            )
        )

    for i, (left, right) in enumerate(pairwise(RECORDS[::2])):
        _, left_key, left_field, left_value, _ = left
        _, right_key, right_field, right_value, _ = right
        cases.append(
            dict(
                id=f"compare-{i + 1}",
                track="parallel",
                query=f"比较生效附件 {left_key} 的{left_field}与 {right_key} 的{right_field}，分别是多少？",
                evidence=[f"{left_key}-生效条款", f"{right_key}-生效条款"],
                answer=[left_value, right_value],
            )
        )

    for subject, key, field, *_ in RECORDS[:5]:
        cases.append(
            dict(
                id=f"missing-{key}",
                track="insufficient",
                query=f"{subject}需要按现行审批附件处理，{field}超时后每次罚款金额是多少？",
                evidence=[],
                answer=None,
            )
        )
    return chunks, cases
