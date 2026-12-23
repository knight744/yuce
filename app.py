# -*- coding: utf-8 -*-
"""
胃肠外科择期全麻手术患者术中低体温风险在线预警系统（v3：低/中/高三档分级 + 拐点动态保温清单）

本地启动方法（与 xgb_hypothermia_model.json、model_meta.json 置于同一文件夹）：
    streamlit run app-v3.py
    （亦可将本文件重命名为 app.py 覆盖原文件后执行：streamlit run app.py）
"""

import io
import json
import os
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import streamlit as st
import xgboost as xgb
from xgboost import XGBClassifier

# ==========================================================
# 页面基础配置与中文字体自动适配（兼容 Windows 本地 & Linux 云端）
# ==========================================================
st.set_page_config(
    page_title='胃肠外科术中低体温风险预警与护理决策系统',
    page_icon='🌡️',
    layout='wide',
    initial_sidebar_state='expanded'
)

def configure_chinese_font():
    candidate_fonts = [
        'Microsoft YaHei', 'SimHei', 'PingFang SC',
        'WenQuanYi Zen Hei', 'Noto Sans CJK SC', 'Arial Unicode MS'
    ]
    available = {f.name for f in fm.fontManager.ttflist}
    for font_name in candidate_fonts:
        if font_name in available:
            plt.rcParams['font.sans-serif'] = [font_name, 'DejaVu Sans']
            break
    else:
        plt.rcParams['font.sans-serif'] = candidate_fonts + ['DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False

configure_chinese_font()

# 自定义简洁医疗风样式（支持低/中/高三档视觉体系）
st.markdown("""
<style>
.main-title {
    font-size: 1.72rem;
    font-weight: 700;
    color: #1B365D;
    margin-bottom: 0.2rem;
}
.sub-title {
    font-size: 0.95rem;
    color: #4A6580;
    margin-bottom: 1.1rem;
}
.risk-card-high {
    background-color: #FFF5F5;
    border-left: 6px solid #D62728;
    border-radius: 6px;
    padding: 0.95rem 1.2rem;
    margin-bottom: 0.75rem;
}
.risk-card-med {
    background-color: #FFFBEB;
    border-left: 6px solid #D97706;
    border-radius: 6px;
    padding: 0.95rem 1.2rem;
    margin-bottom: 0.75rem;
}
.risk-card-low {
    background-color: #F0FDF4;
    border-left: 6px solid #16A34A;
    border-radius: 6px;
    padding: 0.95rem 1.2rem;
    margin-bottom: 0.75rem;
}
.tier-gauge-wrap {
    margin: 0.35rem 0 0.85rem 0;
}
.tier-gauge-bar {
    position: relative;
    height: 12px;
    border-radius: 6px;
    overflow: visible;
    display: flex;
    background: #E5E7EB;
}
.tier-seg-low {
    background: linear-gradient(90deg, #22C55E, #4ADE80);
    border-radius: 6px 0 0 6px;
}
.tier-seg-med {
    background: linear-gradient(90deg, #F59E0B, #FBBF24);
}
.tier-seg-high {
    background: linear-gradient(90deg, #EF4444, #DC2626);
    border-radius: 0 6px 6px 0;
}
.tier-pointer {
    position: absolute;
    top: -4px;
    width: 4px;
    height: 20px;
    background: #1B365D;
    border-radius: 2px;
    box-shadow: 0 0 0 2px #FFFFFF;
}
.tier-gauge-labels {
    display: flex;
    justify-content: space-between;
    font-size: 0.78rem;
    color: #4B5563;
    margin-top: 4px;
}
.tag-warn {
    display: inline-block;
    background-color: #FEE2E2;
    color: #991B1B;
    font-weight: 600;
    padding: 0.2rem 0.6rem;
    border-radius: 999px;
    font-size: 0.84rem;
    margin-right: 0.38rem;
    margin-bottom: 0.35rem;
}
.tag-med {
    display: inline-block;
    background-color: #FEF3C7;
    color: #92400E;
    font-weight: 600;
    padding: 0.2rem 0.6rem;
    border-radius: 999px;
    font-size: 0.84rem;
    margin-right: 0.38rem;
    margin-bottom: 0.35rem;
}
.tag-safe {
    display: inline-block;
    background-color: #DCFCE7;
    color: #166534;
    font-weight: 600;
    padding: 0.2rem 0.6rem;
    border-radius: 999px;
    font-size: 0.84rem;
}
.checklist-panel {
    background-color: #F8FAFC;
    border: 1px solid #D0DCE8;
    border-radius: 8px;
    padding: 0.9rem 1.1rem;
    margin-top: 0.5rem;
}
.stage-title {
    font-size: 0.96rem;
    font-weight: 700;
    color: #1B365D;
    margin-top: 0.45rem;
    margin-bottom: 0.25rem;
    padding-bottom: 0.15rem;
    border-bottom: 1px dashed #CBD5E1;
}
</style>
""", unsafe_allow_html=True)

# ==========================================================
# 纯 Matplotlib 原生 SHAP 瀑布图（无 shap._waterfall 兼容报错）
# ==========================================================
def plot_shap_waterfall(shap_vals, base_val, feature_vals, feature_names, prob, dpi=200):
    shap_vals = np.asarray(shap_vals, dtype=float)
    n = len(shap_vals)

    order = np.argsort(np.abs(shap_vals))
    vals_ord = shap_vals[order]
    names_ord = [feature_names[i] for i in order]
    fvals_ord = [feature_vals[i] for i in order]

    starts = np.zeros(n)
    ends = np.zeros(n)
    cur = float(base_val)
    for k in range(n):
        starts[k] = cur
        cur += vals_ord[k]
        ends[k] = cur
    final_val = cur

    fig, ax = plt.subplots(figsize=(8.6, 5.7), dpi=dpi)
    y_pos = np.arange(n)

    for y in y_pos:
        ax.axhline(y, color='#EAECEF', linestyle=':', linewidth=0.9, zorder=0)

    ax.axvline(base_val, color='#6B7280', linestyle='--', linewidth=1.1, alpha=0.85, zorder=1)
    ax.axvline(final_val, color='#1B365D', linestyle='-.', linewidth=1.2, alpha=0.85, zorder=1)

    all_x = np.concatenate([[base_val, final_val], starts, ends])
    x_min, x_max = all_x.min(), all_x.max()
    x_span = max(x_max - x_min, 0.4)
    xlim_lo = x_min - x_span * 0.24
    xlim_hi = x_max + x_span * 0.26
    ax.set_xlim(xlim_lo, xlim_hi)

    bar_h = 0.62
    for k in range(n):
        v = vals_ord[k]
        st_x, en_x = starts[k], ends[k]
        is_zero = abs(v) < 5e-4
        color = '#9CA3AF' if is_zero else ('#E11D48' if v > 0 else '#0284C7')
        left = min(st_x, en_x)
        width = abs(v)

        if width > x_span * 0.003:
            ax.barh(y_pos[k], width, left=left, height=bar_h, color=color, edgecolor='none', alpha=0.92, zorder=3)
        else:
            ax.plot([st_x, st_x], [y_pos[k] - bar_h / 2, y_pos[k] + bar_h / 2], color='#9CA3AF', linewidth=1.4, zorder=3)

        if k < n - 1:
            ax.plot([en_x, en_x], [y_pos[k] + bar_h / 2, y_pos[k + 1] - bar_h / 2],
                    color='#9CA3AF', linestyle='--', linewidth=0.8, alpha=0.75, zorder=2)

        if is_zero:
            sign_txt = '0.000'
            txt_color = '#6B7280'
        elif v > 0:
            sign_txt = f'+{v:.3f}'
            txt_color = color
        else:
            sign_txt = f'{v:.3f}'
            txt_color = color

        if width >= x_span * 0.14:
            ax.text((st_x + en_x) / 2.0, y_pos[k], sign_txt,
                    ha='center', va='center', color='white', fontsize=8.5, fontweight='bold', zorder=4)
        else:
            if v >= 0:
                ax.text(en_x + x_span * 0.015, y_pos[k], sign_txt,
                        ha='left', va='center', color=txt_color, fontsize=8.5, fontweight='bold', zorder=4)
            else:
                ax.text(en_x - x_span * 0.015, y_pos[k], sign_txt,
                        ha='right', va='center', color=txt_color, fontsize=8.5, fontweight='bold', zorder=4)

    y_labels = []
    for fv, fn in zip(fvals_ord, names_ord):
        fv_str = f'{int(fv)}' if float(fv).is_integer() else f'{float(fv):.2f}'.rstrip('0').rstrip('.')
        y_labels.append(f'{fv_str} = {fn}')

    ax.set_yticks(y_pos)
    ax.set_yticklabels(y_labels, fontsize=9.2, color='#1F2937')

    rel_final = (final_val - xlim_lo) / (xlim_hi - xlim_lo)
    ha_top = 'right' if rel_final > 0.72 else ('left' if rel_final < 0.28 else 'center')
    rel_base = (base_val - xlim_lo) / (xlim_hi - xlim_lo)
    ha_bot = 'right' if rel_base > 0.78 else ('left' if rel_base < 0.22 else 'center')

    ax.text(
        base_val, -0.78, f'E[f(x)] = {base_val:.3f}',
        ha=ha_bot, va='top', fontsize=8.8, color='#4B5563', fontweight='bold',
        bbox=dict(boxstyle='round,pad=0.22', facecolor='white', edgecolor='#D1D5DB', alpha=0.95),
        zorder=5
    )
    ax.text(
        final_val, n - 0.12, f'f(x) = {final_val:.3f}（预测概率 {prob*100:.1f}%）',
        ha=ha_top, va='bottom', fontsize=9.3, color='#1B365D', fontweight='bold',
        bbox=dict(boxstyle='round,pad=0.25', facecolor='#F0F5FA', edgecolor='#93B4D4', alpha=0.95),
        zorder=5
    )

    ax.set_ylim(-1.45, n + 0.65)
    ax.set_xlabel('SHAP 贡献值（Log-Odds，红 = 推高风险，蓝 = 降低风险）', fontsize=10, labelpad=10)
    ax.set_title(f'个体化低体温风险 SHAP 瀑布归因图（预测概率 = {prob*100:.1f}%）',
                 fontsize=11.8, fontweight='bold', color='#1B365D', pad=14)

    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_color('#D1D5DB')
    ax.spines['bottom'].set_color('#9CA3AF')

    plt.tight_layout()
    return fig

# ==========================================================
# 三档风险分级与拐点动态保温清单生成引擎
# ==========================================================
LOW_CUTOFF = 0.28  # 低/中危界值（验证集实测低体温率：低危 19.6% vs 中危 32.6% vs 高危 51.5%，χ²=30.285，P<0.001）

def build_dynamic_nursing_plan(prob, cutoff_high, inp):
    """
    返回：
    - tier_key: 'low' | 'med' | 'high'
    - tier_info: 分级标题、样式、策略摘要
    - triggers: 触发的拐点列表 [(标签文字, 严重度 'high'|'med')]
    - checklist: 按围术期三阶段组织的动态核查条目 dict[stage_name -> list[(item_id, tag, text)]]
    """
    if prob >= cutoff_high:
        tier_key = 'high'
        tier_info = {
            'label': '高风险人群',
            'range_txt': f'预测概率 ≥ {cutoff_high*100:.1f}%（超过最大约登截断值）',
            'summary': '建议启动“一级强化复合保温方案”：入室前 10–30 min 充气式主动预保温 + 术中多模式复合主动加温 + 血压—体温双警报联动。',
            'card_cls': 'risk-card-high',
            'title_color': '#991B1B',
            'num_color': '#D62728',
            'sub_color': '#7F1D1D',
            'icon': '🔴'
        }
    elif prob >= LOW_CUTOFF:
        tier_key = 'med'
        tier_info = {
            'label': '中风险人群',
            'range_txt': f'预测概率 {LOW_CUTOFF*100:.1f}%–{cutoff_high*100:.1f}%',
            'summary': '建议启动“二级强化预防方案”：强化被动保温 + 术中单模式主动加温（充气加温毯或恒温输液），并重点防范触发拐点带来的叠加降温。',
            'card_cls': 'risk-card-med',
            'title_color': '#92400E',
            'num_color': '#D97706',
            'sub_color': '#78350F',
            'icon': '🟠'
        }
    else:
        tier_key = 'low'
        tier_info = {
            'label': '低风险人群',
            'range_txt': f'预测概率 < {LOW_CUTOFF*100:.1f}%',
            'summary': '建议落实“三级常规基础保温方案”：环境控温与常规被动保温 + 连续核心体温监测；若术中突发低血压或手术超时，须即刻升级主动保温。',
            'card_cls': 'risk-card-low',
            'title_color': '#166534',
            'num_color': '#15803D',
            'sub_color': '#14532D',
            'icon': '🟢'
        }

    # 1. 识别触发的术前关键拐点
    triggers = []
    if inp['NRS2002'] >= 3:
        triggers.append((f"NRS2002 = {inp['NRS2002']} 分（≥3 分营养风险拐点）", 'high'))
    if inp['ECOG'] >= 3:
        triggers.append((f"ECOG = {inp['ECOG']} 分（重度体能受限，按最高危外推）", 'high'))
    elif inp['ECOG'] >= 1:
        triggers.append((f"ECOG = {inp['ECOG']} 分（≥1 分体能下降拐点）", 'high'))
    if inp['凝血酶时间'] < 17.5:
        triggers.append((f"凝血酶时间 TT = {inp['凝血酶时间']:.1f} s（<17.5 s 核心拐点）", 'high'))
    if inp['是否阻滞麻醉'] == 1:
        triggers.append(('全麻联合区域神经阻滞（血管扩张再分布风险）', 'med'))
    if inp['BMI'] < 18.5:
        triggers.append((f"低 BMI = {inp['BMI']:.2f} kg/m²（皮下脂肪隔热偏薄）", 'med'))
    if inp['GLIM'] >= 3:
        triggers.append(('中重度 GLIM 营养不良（体成分消耗）', 'med'))
    if inp['手术时间min'] >= 120:
        triggers.append((f"预估手术时间 {int(inp['手术时间min'])} min（≥120 min 长时暴露）", 'med'))
    if inp['ASA等级'] >= 3:
        triggers.append((f"ASA {int(inp['ASA等级'])} 级（高麻醉风险）", 'med'))

    # 2. 按围术期三阶段动态组装个性化保温清单
    stage1 = []  # 术前准备与预保温
    stage2 = []  # 麻醉诱导与体位暴露
    stage3 = []  # 术中动态监测与复合保温

    # --- 分级基础条目 ---
    if tier_key == 'high':
        stage1.append(('base_h1', '高危必选', '入等候区或麻醉诱导前实施 10–30 min 充气式主动预保温（FAW，设定 38–42 ℃），预先提升外周热储备。'))
        stage1.append(('base_h2', '高危必选', '术前 30 min 预热手术间，提前备齐充气加温毯、恒温静脉输液加温仪及 37 ℃ 恒温箱腹腔冲洗液。'))
        stage3.append(('base_h3', '高危必选', '术中全程实施多模式复合主动保温（充气式加温毯 38–42 ℃ + 恒温输血输液加温 + 37 ℃ 恒温冲洗液）。'))
    elif tier_key == 'med':
        stage1.append(('base_m1', '中危必选', '术前转运及等候期间加盖预热棉毯实施强化被动保温，提前备妥充气加温毯或输液加温仪于床旁待命。'))
        stage3.append(('base_m2', '中危必选', '术中常规启动至少一种主动加温措施（优先选用上半身充气式加温毯 38–40 ℃ 或恒温输液加温仪）。'))
    else:
        stage1.append(('base_l1', '低危基础', '术前等候及转运环节落实常规被动保温（双层棉毯覆盖、避免空调出风口直吹），核对基线体温。'))
        stage3.append(('base_l2', '低危基础', '术中落实常规被动保温（非手术野保温单覆盖）与手术间环境温度控制（维持 21–24 ℃）。'))

    # --- 按触发拐点动态追加条目 ---
    if inp['NRS2002'] >= 3 or inp['GLIM'] >= 3:
        nut_tag = '拐点追加：营养不良风险'
        stage1.append(('trig_nut', nut_tag, '协同病房落实术前口服营养补充与 ERAS 规范缩短禁饮（麻醉前 2 h 饮用温热清饮料），并在诱导前加强主动预保温以弥补产热与隔热储备不足。'))

    if inp['ECOG'] >= 1:
        if inp['ECOG'] >= 3:
            stage1.append(('trig_ecog_hi', '极高危外推：ECOG≥3', '患者重度卧床、骨骼肌产热储备极低，建议无视低/中危基准直接升级为高危全程多模式复合主动保温。'))
        else:
            stage1.append(('trig_ecog', '拐点追加：ECOG≥1', '体能储备下降易加速核心降温，尽量缩短患者入室前等待与无遮盖暴露时间，入室即铺垫加温设施。'))

    if inp['凝血酶时间'] < 17.5:
        stage3.append(('trig_tt', '拐点追加：TT<17.5 s', '术前 TT 处于核心高危区间，建议将核心体温监测频次收紧至每 15 min 一次，严控核心体温 ≥ 36.0 ℃，防范低体温诱发凝血级联紊乱与术野渗血。'))

    if inp['是否阻滞麻醉'] == 1:
        stage2.append(('trig_block', '拐点追加：联合阻滞麻醉', '神经阻滞操作及全麻诱导前先行 15–30 min 外周肢体与躯干预加温，缩小核心—外周温度梯度，缓冲交感阻滞血管扩张引发的第 1 小时剧烈再分布降温。'))

    if inp['BMI'] < 18.5:
        stage2.append(('trig_bmi', '拐点追加：低 BMI', '消瘦患者体表面积/体重比高且皮下脂肪层薄，消毒前尽量保留非消毒区覆盖、采用恒温消毒液缩短暴露时间，术中加用下肢保温套最大化覆盖面积。'))

    if inp['ASA等级'] >= 3:
        stage2.append(('trig_asa', '拐点追加：ASA≥3 级', '术前与麻醉医师协同确认血流动力学与血管活性药物预案，减少麻醉诱导期低血压及外周血管骤扩导致的热量流失。'))

    if inp['手术时间min'] >= 120:
        stage3.append(('trig_time', '拐点追加：手术≥120 min', '长时程手术第 2 小时后散热持续累加，建议全程开启 37 ℃ 输液加温仪及恒温腹腔冲洗液，腔镜/机器人气腹有条件时启用加温加湿 CO₂。'))

    # --- 常规体位暴露补充（若 stage2 暂无条目，补一条标准术前铺单控温操作） ---
    if not stage2:
        stage2.append(('base_s2', '标准流程', '皮肤消毒与摆体位（尤其直肠截石位）阶段尽量缩短躯干暴露时长，消毒完毕立即完成手术铺单并覆盖非手术野。'))

    # --- 全层级必选：第二阶段术中血压—体温动态联动兜底（呼应论文 OR=24.978） ---
    stage3.append((
        'base_bp_link', '全层级必选·术中兜底',
        '维持手术间室温 ≥ 21 ℃ 并每 15–30 min 连续监测膀胱/核心体温；一旦术中突发低血压趋势、需快速扩容补液或手术耗时超预期，无论术前评级高低，须即刻升级多模式复合主动保温并确保扩容液体 100% 恒温输注。'
    ))

    checklist = {
        '一、术前准备与预保温阶段（关口前移）': stage1,
        '二、麻醉诱导与体位暴露阶段（削弱再分布）': stage2,
        '三、术中动态监测与复合保温阶段（过程兜底）': stage3,
    }
    return tier_key, tier_info, triggers, checklist

# ==========================================================
# 加载冻结模型与元数据
# ==========================================================
MODEL_FILE = 'xgb_hypothermia_model.json'
META_FILE  = 'model_meta.json'

@st.cache_resource
def load_artifacts():
    if not os.path.exists(MODEL_FILE) or not os.path.exists(META_FILE):
        return None, None
    model = XGBClassifier()
    model.load_model(MODEL_FILE)
    with open(META_FILE, 'r', encoding='utf-8') as f:
        meta = json.load(f)
    return model, meta

model, meta = load_artifacts()

st.markdown('<div class="main-title">🌡️ 胃肠外科患者术中低体温风险预警与个体化护理决策系统</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-title">基于 12 项纯术前特征的 XGBoost 预测模型 · 低/中/高三档风险分层 · 拐点动态保温清单 · SHAP 实时归因</div>',
    unsafe_allow_html=True
)

if model is None:
    st.error(
        '未检测到已导出的模型文件 `xgb_hypothermia_model.json` 或 `model_meta.json`！\n\n'
        '请先在当前目录运行 `python 1_训练并保存XGBoost模型.py` 生成模型文件，然后刷新本页面。'
    )
    st.stop()

FEATURES = meta['features']
CUTOFF   = float(meta.get('cutoff', 0.3728))

DISPLAY_NAMES = {
    'NRS2002': 'NRS2002 营养风险评分',
    '凝血酶时间': '凝血酶时间 TT (s)',
    'ECOG': 'ECOG 体能评分',
    '是否阻滞麻醉': '联合阻滞麻醉',
    '总蛋白TP': '总蛋白 TP (g/L)',
    '白蛋白ALB': '白蛋白 ALB (g/L)',
    'GLIM': 'GLIM 营养不良分级',
    '总胆红素TBIL': '总胆红素 TBIL (μmol/L)',
    '中性粒细胞比例': '中性粒细胞比例',
    'BMI': '体质指数 BMI (kg/m²)',
    'ASA等级': 'ASA 分级',
    '手术时间min': '预估手术时间 (min)'
}

# ==========================================================
# 三档典型病例快捷预设（全部来自内部验证集真实病例）
# ==========================================================
PRESETS = {
    'default': {
        'NRS2002': 2, '凝血酶时间': 17.6, 'ECOG': 0, '是否阻滞麻醉': 0,
        '总蛋白TP': 66.8, '白蛋白ALB': 40.3, 'GLIM': 0, '总胆红素TBIL': 12.3,
        '中性粒细胞比例': 0.61, 'BMI': 23.7, 'ASA等级': 2, '手术时间min': 125
    },
    'high_risk': {  # 内部验证集实测高危病例 #151（预测概率 62.7%）
        'NRS2002': 3, '凝血酶时间': 15.9, 'ECOG': 2, '是否阻滞麻醉': 1,
        '总蛋白TP': 59.2, '白蛋白ALB': 35.1, 'GLIM': 2, '总胆红素TBIL': 17.6,
        '中性粒细胞比例': 0.40, 'BMI': 18.26, 'ASA等级': 3, '手术时间min': 85
    },
    'med_risk': {   # 内部验证集实测中危病例 #75（预测概率 34.3%，触发阻滞麻醉 + 手术时间≥120 min）
        'NRS2002': 2, '凝血酶时间': 18.7, 'ECOG': 0, '是否阻滞麻醉': 1,
        '总蛋白TP': 75.8, '白蛋白ALB': 41.7, 'GLIM': 0, '总胆红素TBIL': 12.6,
        '中性粒细胞比例': 0.54, 'BMI': 25.00, 'ASA等级': 2, '手术时间min': 198
    },
    'low_risk': {   # 内部验证集实测低危病例 #521（预测概率 12.6%）
        'NRS2002': 1, '凝血酶时间': 20.4, 'ECOG': 0, '是否阻滞麻醉': 0,
        '总蛋白TP': 63.7, '白蛋白ALB': 42.9, 'GLIM': 0, '总胆红素TBIL': 9.1,
        '中性粒细胞比例': 0.62, 'BMI': 22.15, 'ASA等级': 2, '手术时间min': 86
    }
}

for k, v in PRESETS['default'].items():
    if k not in st.session_state:
        st.session_state[k] = v

def apply_preset(preset_key):
    for k, v in PRESETS[preset_key].items():
        st.session_state[k] = v

# ==========================================================
# 侧边栏：三档演示病例 + 分级标准与模型概要
# ==========================================================
with st.sidebar:
    st.header('三档演示病例快捷填充')
    st.caption('一键填入内部验证集真实病例，用于答辩演示与论文截图：')
    if st.button('🔴 加载高危病例（#151 · 62.7%）', use_container_width=True):
        apply_preset('high_risk')
    if st.button('🟠 加载中危病例（#75 · 34.3%）', use_container_width=True):
        apply_preset('med_risk')
    if st.button('🟢 加载低危病例（#521 · 12.6%）', use_container_width=True):
        apply_preset('low_risk')
    if st.button('↺ 恢复队列中位基线值', use_container_width=True):
        apply_preset('default')

    st.divider()
    st.subheader('三档风险分层标准')
    st.markdown(
        f"- 🟢 **低危**（`< {LOW_CUTOFF*100:.1f}%`）：验证集实测发生率 `19.6%`\n"
        f"- 🟠 **中危**（`{LOW_CUTOFF*100:.1f}%–{CUTOFF*100:.1f}%`）：实测发生率 `32.6%`\n"
        f"- 🔴 **高危**（`≥ {CUTOFF*100:.1f}%`）：实测发生率 `51.5%`\n"
        f"*(验证集三档分层差异 χ²=30.285，P<0.001)*"
    )

    st.divider()
    st.subheader('模型核验概要')
    st.markdown(
        f"- **算法框架**：XGBoost（纯术前 12 特征）\n"
        f"- **内部验证集 AUC**：`{meta.get('val_auc', 0.6739):.3f}`\n"
        f"- **内部验证集 Brier**：`{meta.get('val_brier', 0.2171):.4f}`\n"
        f"- **约登截断值（高危线）**：`{CUTOFF*100:.1f}%`"
    )
    st.caption('免责声明：本工具仅作为手术室围术期体温护理辅助参考，不能替代麻醉医师与手术团队的临床综合判断。')

# ==========================================================
# 主界面左右两栏：左侧录入 12 项纯术前指标，右侧输出三档决策 + 动态清单 + SHAP
# ==========================================================
col_in, col_out = st.columns([1.0, 1.4], gap='large')

with col_in:
    st.subheader('一、术前 12 项基线指标录入')

    with st.expander('1. 营养与体能状态评估（4 项）', expanded=True):
        c1, c2 = st.columns(2)
        with c1:
            nrs2002 = st.selectbox(
                'NRS2002 营养风险评分', options=[0, 1, 2, 3, 4, 5, 6],
                key='NRS2002', help='≥3 分触发营养风险拐点'
            )
            glim_labels = {
                0: '0 - 无营养不良', 1: '1 - 轻度营养不良', 2: '2 - 轻中度营养不良',
                3: '3 - 中度营养不良', 4: '4 - 重度营养不良'
            }
            glim = st.selectbox(
                'GLIM 营养不良分级', options=[0, 1, 2, 3, 4],
                format_func=lambda x: glim_labels[x], key='GLIM'
            )
        with c2:
            ecog_labels = {
                0: '0 分（活动能力完全正常）',
                1: '1 分（轻体力活动受限）',
                2: '2 分（生活自理但丧失工作能力，日间卧床<50%）',
                3: '3 分（仅部分自理，日间卧床>50%）',
                4: '4 分（完全卧床，生活不能自理）'
            }
            ecog = st.selectbox(
                'ECOG 体能状态评分', options=[0, 1, 2, 3, 4],
                format_func=lambda x: ecog_labels[x], key='ECOG',
                help='临床量表共 0–5 分（5 分为死亡，择期手术不纳入）；建模队列实际分布为 0–2 分，≥1 分触发正向拐点，3–4 分按最高危分支外推'
            )
            bmi = st.number_input(
                '体质指数 BMI (kg/m²)', min_value=12.0, max_value=55.0,
                step=0.1, format='%.2f', key='BMI'
            )

    with st.expander('2. 术前实验室连续检验指标（5 项）', expanded=True):
        c3, c4 = st.columns(2)
        with c3:
            tt = st.number_input(
                '凝血酶时间 TT (s)', min_value=10.0, max_value=35.0,
                step=0.1, format='%.1f', key='凝血酶时间',
                help='<17.5 s 时低体温风险贡献显著升高'
            )
            tp = st.number_input(
                '总蛋白 TP (g/L)', min_value=35.0, max_value=100.0,
                step=0.5, format='%.1f', key='总蛋白TP'
            )
            tbil = st.number_input(
                '总胆红素 TBIL (μmol/L)', min_value=1.0, max_value=200.0,
                step=0.5, format='%.1f', key='总胆红素TBIL'
            )
        with c4:
            alb = st.number_input(
                '白蛋白 ALB (g/L)', min_value=18.0, max_value=60.0,
                step=0.5, format='%.1f', key='白蛋白ALB'
            )
            neut = st.number_input(
                '中性粒细胞比例 (0.10–0.99)', min_value=0.10, max_value=0.99,
                step=0.01, format='%.2f', key='中性粒细胞比例'
            )

    with st.expander('3. 麻醉与手术预估指标（3 项）', expanded=True):
        c5, c6 = st.columns(2)
        with c5:
            asa_labels = {1: 'I 级', 2: 'II 级', 3: 'III 级', 4: 'IV 级'}
            asa = st.selectbox(
                'ASA 麻醉分级', options=[1, 2, 3, 4],
                format_func=lambda x: asa_labels[x], key='ASA等级'
            )
            block_labels = {0: '否（单纯静吸复合全麻）', 1: '是（全麻联合区域神经阻滞）'}
            block = st.selectbox(
                '是否联合阻滞麻醉', options=[0, 1],
                format_func=lambda x: block_labels[x], key='是否阻滞麻醉'
            )
        with c6:
            op_time = st.number_input(
                '术前预估手术时间 (min)', min_value=30, max_value=480,
                step=5, key='手术时间min'
            )

# 组装单样本输入（严格对齐训练特征顺序）
input_dict = {
    'NRS2002': nrs2002,
    '凝血酶时间': tt,
    'ECOG': ecog,
    '是否阻滞麻醉': block,
    '总蛋白TP': tp,
    '白蛋白ALB': alb,
    'GLIM': glim,
    '总胆红素TBIL': tbil,
    '中性粒细胞比例': neut,
    'BMI': bmi,
    'ASA等级': asa,
    '手术时间min': op_time
}
X_one = pd.DataFrame([[input_dict[f] for f in FEATURES]], columns=FEATURES)

# 实时预测与精确 TreeSHAP 计算
prob = float(model.predict_proba(X_one)[0, 1])
dmat = xgb.DMatrix(X_one, feature_names=FEATURES)
contribs = model.get_booster().predict(dmat, pred_contribs=True)[0]
shap_vals = contribs[:-1]
base_val  = float(contribs[-1])

tier_key, tier_info, triggers, checklist = build_dynamic_nursing_plan(prob, CUTOFF, input_dict)

# ==========================================================
# 右侧：三档风险卡片 + 三段式仪表条 + 拐点标签 + 动态保温核查清单 + SHAP 瀑布图
# ==========================================================
with col_out:
    st.subheader('二、低/中/高三档风险分层与个体化保温清单')

    # 1. 三档风险主卡片
    st.markdown(f"""
    <div class="{tier_info['card_cls']}">
        <div style="font-size:1.05rem; color:{tier_info['title_color']}; font-weight:700;">
            {tier_info['icon']} 术中低体温风险分级：{tier_info['label']}（{tier_info['range_txt']}）
        </div>
        <div style="font-size:2.3rem; color:{tier_info['num_color']}; font-weight:800; margin:0.2rem 0;">
            {prob*100:.1f}%
        </div>
        <div style="font-size:0.9rem; color:{tier_info['sub_color']};">{tier_info['summary']}</div>
    </div>
    """, unsafe_allow_html=True)

    # 2. 三段式风险区间进度标尺（低危 0-28% | 中危 28-37.3% | 高危 37.3-100%）
    low_pct  = LOW_CUTOFF * 100.0
    med_pct  = (CUTOFF - LOW_CUTOFF) * 100.0
    high_pct = 100.0 - CUTOFF * 100.0
    ptr_pct  = min(max(prob * 100.0, 0.5), 99.2)

    st.markdown(f"""
    <div class="tier-gauge-wrap">
        <div class="tier-gauge-bar">
            <div class="tier-seg-low" style="width:{low_pct:.1f}%;"></div>
            <div class="tier-seg-med" style="width:{med_pct:.1f}%;"></div>
            <div class="tier-seg-high" style="width:{high_pct:.1f}%;"></div>
            <div class="tier-pointer" style="left:calc({ptr_pct:.1f}% - 2px);" title="当前预测概率 {prob*100:.1f}%"></div>
        </div>
        <div class="tier-gauge-labels">
            <span>0%（低危区 &lt;{LOW_CUTOFF*100:.1f}%）</span>
            <span>中危区 {LOW_CUTOFF*100:.1f}%–{CUTOFF*100:.1f}%</span>
            <span>高危区 ≥{CUTOFF*100:.1f}%（100%）</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # 3. 已触发的术前预警拐点徽章
    if triggers:
        tags_html = ''.join([
            f'<span class="{"tag-warn" if sev == "high" else "tag-med"}">⚡ {txt}</span>'
            for txt, sev in triggers
        ])
        st.markdown(f'**已触发术前高危/警示拐点（共 {len(triggers)} 项）**：<br>{tags_html}', unsafe_allow_html=True)
    else:
        st.markdown('**术前预警拐点核查**：<span class="tag-safe">未触发术前核心预警拐点</span>', unsafe_allow_html=True)

    if ecog >= 3:
        st.warning('外推提示：建模队列（n = 1,452）择期手术患者术前 ECOG 实际范围为 0–2 分。当前录入的 3–4 分属于模型外推区间，建议直接按极高危强化复合保温。')

    # 4. 动态生成的个体化围术期保温核查清单（交互勾选 + 统计）
    total_items = sum(len(v) for v in checklist.values())
    st.markdown(f'#### 📋 个体化手术室动态保温核查清单（已自动匹配 **{total_items}** 项措施）')

    checked_count = 0
    export_lines = [
        f'胃肠外科术中低体温个体化保温核查清单',
        f'预测概率：{prob*100:.1f}% | 风险分级：{tier_info["label"]}',
        f'触发拐点：{"；".join([t[0] for t in triggers]) if triggers else "无"}',
        '-' * 50
    ]

    with st.container(border=True):
        for stage_title, items in checklist.items():
            st.markdown(f'<div class="stage-title">{stage_title}</div>', unsafe_allow_html=True)
            export_lines.append(f'\n{stage_title}')
            for item_id, badge, desc in items:
                is_checked = st.checkbox(
                    f'**【{badge}】** {desc}',
                    value=False,
                    key=f'chk_{tier_key}_{item_id}'
                )
                if is_checked:
                    checked_count += 1
                export_lines.append(f'  [{"√" if is_checked else " "}] 【{badge}】{desc}')

        c_prog, c_dl = st.columns([1.4, 1.0])
        with c_prog:
            st.caption(f'当前巡回护士核查进度：**{checked_count} / {total_items}** 项已完成勾选')
        with c_dl:
            st.download_button(
                label='📥 导出本次个体化保温清单 (.txt)',
                data='\n'.join(export_lines).encode('utf-8-sig'),
                file_name=f'术中低体温个体化保温清单_{tier_info["label"]}_{prob*100:.0f}pct.txt',
                mime='text/plain',
                use_container_width=True
            )

    # 5. 实时 SHAP 单样本瀑布归因图 + 一键导出 300 DPI 高清论文配图
    st.markdown('---')
    st.subheader('三、SHAP 单样本个体化归因解析图（Waterfall Plot）')
    disp_feature_names = [DISPLAY_NAMES.get(f, f) for f in FEATURES]

    fig = plot_shap_waterfall(
        shap_vals=shap_vals,
        base_val=base_val,
        feature_vals=X_one.iloc[0].values,
        feature_names=disp_feature_names,
        prob=prob,
        dpi=200
    )
    st.pyplot(fig, clear_figure=True)
    plt.close(fig)

    # 生成 300 DPI 高清版本供论文直接插图下载
    buf = io.BytesIO()
    fig_hd = plot_shap_waterfall(
        shap_vals=shap_vals,
        base_val=base_val,
        feature_vals=X_one.iloc[0].values,
        feature_names=disp_feature_names,
        prob=prob,
        dpi=300
    )
    fig_hd.savefig(buf, format='png', dpi=300, bbox_inches='tight')
    plt.close(fig_hd)
    buf.seek(0)

    c_cap, c_btn = st.columns([1.7, 1.0])
    with c_cap:
        st.caption('注：红色条形表示该项术前特征正向推高术中低体温风险，蓝色条形表示降低风险；横轴为对数几率（Log-Odds）尺度，经 Sigmoid 变换即得最终个体化预测概率。')
    with c_btn:
        st.download_button(
            label='🖼️ 下载 300 DPI 高清 SHAP 图',
            data=buf.getvalue(),
            file_name=f'SHAP单样本瀑布图_{tier_info["label"]}_{prob*100:.1f}pct.png',
            mime='image/png',
            use_container_width=True
        )
