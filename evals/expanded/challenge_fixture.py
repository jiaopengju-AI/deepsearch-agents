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


ADDITIONAL_RECORDS = (
    ("移动收银终端重复扣款", "PA-619", "告警时限", "9 分钟", "17 分钟"),
    ("售后上门预约地址冲突", "RC-734", "调整期限", "17 小时", "28 小时"),
    ("大促优惠券批量冻结", "TJ-205", "解冻窗口", "7 小时", "11 小时"),
    ("生鲜分拣标签漏印", "WK-482", "复查期限", "4 小时", "6 小时"),
    ("海外站点结算币种错配", "YU-361", "对账期限", "7 个工作日", "11 个工作日"),
    ("洗衣房代收单据遗失", "AZ-874", "补录期限", "13 小时", "21 小时"),
    ("库存盘点序列号重复", "BE-964", "更正期限", "8 个工作日", "13 个工作日"),
    ("上架审核商品主图侵权投诉", "CG-153", "反馈时限", "27 分钟", "41 分钟"),
    ("酒店联名积分未入账", "DL-802", "申诉期限", "14 个工作日", "20 个工作日"),
    ("跨仓调拨托盘封条不符", "EM-125", "隔离时限", "31 分钟", "46 分钟"),
    ("商家提现批次重复生成", "FH-547", "复查期限", "11 小时", "19 小时"),
    ("地铁驿站包裹柜电量异常", "GS-419", "派单时限", "16 分钟", "22 分钟"),
    ("学员线上证书姓名写错", "HK-683", "补发期限", "5 个工作日", "8 个工作日"),
    ("合作餐厅订餐发票抬头欠缺", "ID-932", "补录期限", "23 小时", "33 小时"),
    ("包裹运单跨境地址截断", "JA-476", "回填窗口", "10 小时", "14 小时"),
    ("主播提现账户名不一致", "KB-806", "复审期限", "4 个工作日", "9 个工作日"),
    ("连锁药房配送签收缺页", "LC-302", "归档期限", "11 个工作日", "16 个工作日"),
    ("促销立减活动比例错录", "MD-571", "更正期限", "33 分钟", "45 分钟"),
    ("自营会员生日礼包漏发", "NE-684", "补送期限", "26 小时", "36 小时"),
    ("工程巡检记录未同步", "OF-295", "补录期限", "8 小时", "15 小时"),
    ("教育机构分校退费跨期", "PG-726", "通报时限", "43 分钟", "52 分钟"),
    ("企业内部展会展位冲突", "RH-348", "改派窗口", "7 小时", "13 小时"),
    ("快递站暂存凭据打不开", "SI-912", "报修时限", "22 分钟", "30 分钟"),
    ("网站促销专题图片链接失效", "TK-465", "恢复时限", "19 分钟", "34 分钟"),
    ("样品寄送重量单位错误", "UL-807", "更正期限", "25 分钟", "37 分钟"),
    ("场馆设备预约名单重叠", "VM-179", "移交期限", "16 小时", "29 小时"),
    ("周转箱回收扫码记录缺失", "WN-508", "回填窗口", "14 小时", "22 小时"),
    ("公共停车场月卡续费异常", "XO-617", "申诉期限", "12 个工作日", "17 个工作日"),
    ("社区团购自提门店改址", "YP-439", "公告时限", "28 分钟", "39 分钟"),
    ("公益捐赠收据归属部门错填", "ZQ-754", "更正期限", "3 个工作日", "7 个工作日"),
    ("办公楼访客系统名单过期", "FS-217", "刷新时限", "12 分钟", "26 分钟"),
    ("温控包装回寄确认超期", "MR-381", "追踪期限", "21 小时", "32 小时"),
)


def build_fixture(*, expanded: bool = False):
    selected_records = RECORDS + ADDITIONAL_RECORDS if expanded else RECORDS
    chunks = []
    cases = []

    def add(key, kind, text):
        doc = f"{key}-{kind}"
        chunks.append(Chunk(doc, doc, text, dict(title=doc, page=1)))
        return doc

    for subject, key, field, value, old_value in selected_records:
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

    for i, (left, right) in enumerate(pairwise(selected_records[::2])):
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

    for subject, key, field, *_ in selected_records[: 21 if expanded else 5]:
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
