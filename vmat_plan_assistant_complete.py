
import io
import json
from datetime import datetime
from dataclasses import dataclass
from typing import Dict, List, Optional

import pandas as pd
import streamlit as st


# =========================================================
# ページ設定
# =========================================================
st.set_page_config(
    page_title="VMAT Plan Assistant",
    page_icon="🎯",
    layout="centered",
)

st.title("🎯 VMAT Plan Assistant")
st.caption("スマホ対応版｜Optimize条件・Beam候補・修正案を1画面ずつ確認")


st.warning(
    "本アプリは教育・初期検討支援用です。表示される条件は治療指示や最終計画を代替しません。"
    "必ず施設プロトコル、医師指示、TPS・装置コミッショニング、衝突確認、DVH、線量分布、患者QAで確認してください。"

)

st.markdown(
    """
    <style>
    /* スマホ向け余白 */
    .block-container {
        padding-top: 1rem;
        padding-bottom: 2rem;
        padding-left: 0.8rem;
        padding-right: 0.8rem;
        max-width: 860px;
    }

    /* タイトルをスマホで収める */
    h1 {
        font-size: 1.65rem !important;
        line-height: 1.25 !important;
        margin-bottom: 0.25rem !important;
    }

    h2 {
        font-size: 1.25rem !important;
    }

    h3 {
        font-size: 1.08rem !important;
    }

    /* タブを横スクロール可能に */
    [data-baseweb="tab-list"] {
        gap: 0.25rem;
        overflow-x: auto;
        white-space: nowrap;
        scrollbar-width: thin;
    }

    [data-baseweb="tab"] {
        flex: 0 0 auto;
        padding-left: 0.7rem;
        padding-right: 0.7rem;
        font-size: 0.92rem;
    }

    /* ボタンを大きく */
    .stButton > button,
    .stDownloadButton > button {
        min-height: 3rem;
        font-size: 1rem;
        font-weight: 700;
        border-radius: 0.8rem;
    }

    /* 入力欄をタップしやすく */
    input, textarea {
        font-size: 16px !important;
    }

    /* 表の文字を少し小さく */
    [data-testid="stDataFrame"] {
        font-size: 0.84rem;
    }

    /* スマホでは列を縦積みにする */
    @media (max-width: 700px) {
        [data-testid="stHorizontalBlock"] {
            flex-direction: column;
            gap: 0.4rem;
        }

        [data-testid="column"] {
            width: 100% !important;
            flex: 1 1 100% !important;
            min-width: 100% !important;
        }

        .block-container {
            padding-left: 0.55rem;
            padding-right: 0.55rem;
        }

        [data-testid="stDataFrame"] {
            overflow-x: auto;
        }

        .stAlert {
            font-size: 0.9rem;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# =========================================================
# 共通データ
# =========================================================
@dataclass
class Objective:
    roi: str
    objective: str
    dose_gy: float
    volume_pct: Optional[float]
    weight: int
    priority: str
    note: str


SITE_OARS: Dict[str, List[str]] = {
    "前立腺": ["Rectum", "Bladder", "Femoral Head L", "Femoral Head R"],
    "頭頸部": ["Spinal Cord", "Brainstem", "Parotid L", "Parotid R", "Oral Cavity"],
    "肺（通常分割）": ["Lung-PTV", "Spinal Cord", "Esophagus", "Heart"],
    "肺SBRT": ["Lung-PTV", "Spinal Cord", "Esophagus", "Chest Wall", "Heart"],
    "乳房": ["Ipsilateral Lung", "Heart", "Contralateral Breast", "Contralateral Lung"],
    "脳SRT": ["Brainstem", "Optic Chiasm", "Optic Nerve L", "Optic Nerve R", "Normal Brain"],
    "骨盤": ["Rectum", "Bladder", "Bowel", "Femoral Head L", "Femoral Head R"],
    "食道": ["Lung", "Spinal Cord", "Heart"],
    "膵臓": ["Duodenum", "Stomach", "Small Bowel", "Spinal Cord", "Kidney L", "Kidney R"],
}


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(value, high))


def overlap_adjustment(overlap_pct: float) -> tuple[int, str]:
    if overlap_pct < 5:
        return 15, "PTVとの重複が小さいため、OAR制約をやや強めてもよい"
    if overlap_pct < 15:
        return 5, "PTVとの重複は中等度。PTV被覆を確認しながら調整"
    if overlap_pct < 30:
        return -5, "PTVとの重複が大きい。minus PTV ROIの使用を検討"
    return -15, "PTVとの重複が非常に大きい。重複部と非重複部を分ける"


def build_ptv_objectives(
    rx: float,
    tps: str,
    coverage_pct: float,
    hotspot_pct: float,
) -> List[Objective]:
    ptv_weight = 120 if tps == "Precision" else 100
    return [
        Objective(
            "PTV",
            "Min DVH",
            round(rx * coverage_pct / 100, 2),
            95.0,
            ptv_weight,
            "最優先",
            "D95の初期目標。施設基準に合わせて調整",
        ),
        Objective(
            "PTV",
            "Uniform Dose",
            round(rx, 2),
            None,
            max(60, ptv_weight - 30),
            "高",
            "PTV内のHot/Cold Spotを均す",
        ),
        Objective(
            "PTV",
            "Max Dose",
            round(rx * hotspot_pct / 100, 2),
            None,
            max(40, ptv_weight - 50),
            "中",
            "過度なHot Spot抑制。強すぎると被覆低下に注意",
        ),
    ]


def build_site_objectives(
    site: str,
    rx: float,
    tps: str,
    overlaps: Dict[str, float],
    ring_strength: str,
) -> List[Objective]:
    objs: List[Objective] = []
    base_weight = 70 if tps == "Precision" else 60

    def add_oar(
        roi: str,
        obj: str,
        dose_ratio: float,
        volume: Optional[float],
        weight: int,
        priority: str,
        note: str,
    ) -> None:
        overlap = overlaps.get(roi, 0.0)
        delta, overlap_note = overlap_adjustment(overlap)
        objs.append(
            Objective(
                roi=roi,
                objective=obj,
                dose_gy=round(rx * dose_ratio, 2),
                volume_pct=volume,
                weight=int(clamp(weight + delta, 20, 150)),
                priority=priority,
                note=f"{note}／{overlap_note}",
            )
        )

    if site == "前立腺":
        add_oar("Rectum", "Max DVH", 0.90, 20, base_weight + 20, "高", "高線量域制御")
        add_oar("Rectum", "Max DVH", 0.75, 40, base_weight, "中", "中線量域制御")
        add_oar("Bladder", "Max DVH", 0.85, 25, base_weight, "中", "高線量域制御")
        add_oar("Femoral Head L", "Max Dose", 0.60, None, base_weight - 20, "低", "過剰に強くしない")
        add_oar("Femoral Head R", "Max Dose", 0.60, None, base_weight - 20, "低", "過剰に強くしない")

    elif site == "頭頸部":
        add_oar("Spinal Cord", "Max Dose", 0.65, None, base_weight + 35, "最優先", "Serial OAR")
        add_oar("Brainstem", "Max Dose", 0.75, None, base_weight + 30, "最優先", "Serial OAR")
        add_oar("Parotid L", "Max EUD", 0.40, None, base_weight, "中", "平均線量低減")
        add_oar("Parotid R", "Max EUD", 0.40, None, base_weight, "中", "平均線量低減")
        add_oar("Oral Cavity", "Max DVH", 0.50, 50, base_weight - 5, "中", "中低線量域制御")

    elif site == "肺（通常分割）":
        add_oar("Lung-PTV", "Max DVH", 0.33, 20, base_weight + 10, "高", "肺高線量域制御")
        add_oar("Lung-PTV", "Max EUD", 0.25, None, base_weight, "中", "平均肺線量低減")
        add_oar("Spinal Cord", "Max Dose", 0.75, None, base_weight + 30, "最優先", "Serial OAR")
        add_oar("Esophagus", "Max DVH", 0.85, 20, base_weight, "中", "高線量域制御")
        add_oar("Heart", "Max DVH", 0.50, 30, base_weight - 5, "中", "中線量域制御")

    elif site == "肺SBRT":
        add_oar("Lung-PTV", "Max DVH", 0.35, 10, base_weight + 15, "高", "高線量肺体積を抑制")
        add_oar("Lung-PTV", "Max EUD", 0.20, None, base_weight, "中", "平均肺線量低減")
        add_oar("Spinal Cord", "Max Dose", 0.45, None, base_weight + 35, "最優先", "Serial OAR")
        add_oar("Esophagus", "Max Dose", 0.55, None, base_weight + 15, "高", "最大線量制御")
        add_oar("Chest Wall", "Max DVH", 0.60, 30, base_weight, "中", "胸壁高線量域制御")
        add_oar("Heart", "Max Dose", 0.60, None, base_weight + 5, "中", "最大線量制御")

    elif site == "乳房":
        add_oar("Ipsilateral Lung", "Max DVH", 0.40, 20, base_weight + 10, "高", "肺高線量域制御")
        add_oar("Heart", "Max EUD", 0.15, None, base_weight + 15, "高", "平均心線量低減")
        add_oar("Contralateral Breast", "Max Dose", 0.10, None, base_weight, "中", "対側乳房低線量抑制")
        add_oar("Contralateral Lung", "Max Dose", 0.10, None, base_weight, "中", "対側肺低線量抑制")

    elif site == "脳SRT":
        add_oar("Brainstem", "Max Dose", 0.50, None, base_weight + 35, "最優先", "Serial OAR")
        add_oar("Optic Chiasm", "Max Dose", 0.35, None, base_weight + 35, "最優先", "Serial OAR")
        add_oar("Optic Nerve L", "Max Dose", 0.35, None, base_weight + 35, "最優先", "Serial OAR")
        add_oar("Optic Nerve R", "Max Dose", 0.35, None, base_weight + 35, "最優先", "Serial OAR")
        add_oar("Normal Brain", "Max DVH", 0.50, 10, base_weight, "中", "正常脳の中高線量域抑制")

    elif site == "骨盤":
        add_oar("Rectum", "Max DVH", 0.85, 30, base_weight + 10, "高", "高線量域制御")
        add_oar("Bladder", "Max DVH", 0.80, 35, base_weight, "中", "高線量域制御")
        add_oar("Bowel", "Max Dose", 0.90, None, base_weight + 20, "高", "最大線量制御")
        add_oar("Femoral Head L", "Max Dose", 0.65, None, base_weight - 15, "低", "大腿骨頭保護")
        add_oar("Femoral Head R", "Max Dose", 0.65, None, base_weight - 15, "低", "大腿骨頭保護")

    elif site == "食道":
        add_oar("Lung", "Max DVH", 0.40, 20, base_weight + 10, "高", "肺高線量域抑制")
        add_oar("Spinal Cord", "Max Dose", 0.75, None, base_weight + 35, "最優先", "Serial OAR")
        add_oar("Heart", "Max DVH", 0.60, 30, base_weight, "中", "心臓中高線量域抑制")

    elif site == "膵臓":
        add_oar("Duodenum", "Max Dose", 0.90, None, base_weight + 30, "最優先", "消化管最大線量制御")
        add_oar("Stomach", "Max Dose", 0.90, None, base_weight + 25, "最優先", "消化管最大線量制御")
        add_oar("Small Bowel", "Max Dose", 0.90, None, base_weight + 25, "最優先", "消化管最大線量制御")
        add_oar("Spinal Cord", "Max Dose", 0.75, None, base_weight + 30, "高", "Serial OAR")
        add_oar("Kidney L", "Max EUD", 0.35, None, base_weight, "中", "平均腎線量低減")
        add_oar("Kidney R", "Max EUD", 0.35, None, base_weight, "中", "平均腎線量低減")

    ring_weight_map = {"弱め": 40, "標準": 65, "強め": 90}
    ring_weight = ring_weight_map[ring_strength]

    objs.extend([
        Objective("Ring 1", "Max Dose / Dose Fall Off", round(rx * 0.95, 2), None, ring_weight, "中",
                  "PTV直外の高線量域制御。強すぎるとPTV辺縁Cold Spotに注意"),
        Objective("Ring 2", "Max Dose / Dose Fall Off", round(rx * 0.70, 2), None,
                  max(30, ring_weight - 10), "中", "中間線量域制御"),
        Objective("Body-PTV", "Max Dose", round(rx * 1.03, 2), None,
                  max(25, ring_weight - 20), "低", "PTV外Hot Spot抑制"),
    ])
    return objs


# =========================================================
# Beam / Arc候補
# =========================================================
def arc_text(start: int, stop: int, direction: str) -> str:
    return f"{start}° → {stop}° {direction}"


def build_beam_candidates(
    site: str,
    laterality: str,
    ap_position: str,
    si_position: str,
    depth: str,
    avoid_side: str,
    metal: str,
    max_arcs: int,
    allow_noncoplanar: bool,
) -> pd.DataFrame:
    rows = []

    def add(
        rank: int,
        technique: str,
        arc_count: int,
        arc1: str,
        arc2: str = "",
        arc3: str = "",
        collimator: str = "30° / 330°",
        couch: str = "0°",
        reason: str = "",
        caution: str = "",
    ):
        rows.append({
            "順位": rank,
            "照射法": technique,
            "Arc数": arc_count,
            "Arc 1": arc1,
            "Arc 2": arc2,
            "Arc 3": arc3,
            "Collimator候補": collimator,
            "Couch候補": couch,
            "候補理由": reason,
            "注意点": caution,
        })

    # 前立腺・骨盤
    if site in ["前立腺", "骨盤"]:
        if metal == "なし":
            add(1, "Full Arc", min(2, max_arcs),
                arc_text(181, 179, "CW"),
                arc_text(179, 181, "CCW") if max_arcs >= 2 else "",
                reason="中央骨盤標的では全周方向からの変調を確保しやすい",
                caution="直腸・膀胱との重なり、寝台モデル、衝突を確認")
            add(2, "Partial Arc", min(2, max_arcs),
                arc_text(210, 150, "CW"),
                arc_text(150, 210, "CCW") if max_arcs >= 2 else "",
                reason="前方通過を減らしたい場合の代替候補",
                caution="角度制限で自由度が低下する可能性")
        else:
            avoid = "左" if metal == "左人工股関節" else "右" if metal == "右人工股関節" else "両側"
            add(1, "Metal avoidance Partial Arc", min(2, max_arcs),
                arc_text(220, 140, "CW"),
                arc_text(140, 220, "CCW") if max_arcs >= 2 else "",
                reason=f"{avoid}人工股関節方向の通過を減らす候補",
                caution="金属方向を完全に避けられるかBEVで確認")
            add(2, "Split Partial Arc", min(2, max_arcs),
                arc_text(200, 20, "CW"),
                arc_text(160, 340, "CCW") if max_arcs >= 2 else "",
                reason="左右の回避方向を分けて自由度を確保",
                caution="開始・停止角度は実際の金属位置で調整")

    # 肺
    elif site in ["肺（通常分割）", "肺SBRT"]:
        if laterality == "右":
            add(1, "Ipsilateral Partial Arc", min(2, max_arcs),
                arc_text(200, 20, "CW"),
                arc_text(20, 200, "CCW") if max_arcs >= 2 else "",
                reason="右側病変で対側肺の通過を減らす候補",
                caution="心臓・脊髄・胸壁・食道線量を確認")
        elif laterality == "左":
            add(1, "Ipsilateral Partial Arc", min(2, max_arcs),
                arc_text(340, 160, "CW"),
                arc_text(160, 340, "CCW") if max_arcs >= 2 else "",
                reason="左側病変で対側肺の通過を減らす候補",
                caution="心臓・LAD近傍、胸壁線量を確認")
        else:
            add(1, "Full Arc", min(2, max_arcs),
                arc_text(181, 179, "CW"),
                arc_text(179, 181, "CCW") if max_arcs >= 2 else "",
                reason="中央病変または左右差が小さい場合",
                caution="両肺低線量拡散を確認")
        add(2, "Short Partial Arc", min(2, max_arcs),
            arc_text(220 if laterality == "右" else 320, 20 if laterality == "右" else 140, "CW"),
            reason="SBRTで低線量拡散を抑える代替候補",
            caution="Arcが短すぎると変調自由度不足")
        if allow_noncoplanar and site == "肺SBRT" and max_arcs >= 3:
            add(3, "Coplanar + Non-coplanar", 3,
                arc_text(200, 20, "CW"),
                arc_text(20, 200, "CCW"),
                "短いNon-coplanar Arc",
                couch="±10°〜20°候補",
                reason="小病変で線量勾配改善を狙う候補",
                caution="衝突確認が必須。施設運用・装置制限に従う")

    # 乳房
    elif site == "乳房":
        if laterality == "左":
            add(1, "Tangential Partial Arc", min(2, max_arcs),
                arc_text(300, 160, "CW"),
                arc_text(160, 300, "CCW") if max_arcs >= 2 else "",
                collimator="10°〜20° / 340°〜350°",
                reason="左乳房で心臓・対側乳房への通過を抑える候補",
                caution="心臓・LAD・同側肺・低線量bathを確認")
        elif laterality == "右":
            add(1, "Tangential Partial Arc", min(2, max_arcs),
                arc_text(200, 60, "CW"),
                arc_text(60, 200, "CCW") if max_arcs >= 2 else "",
                collimator="10°〜20° / 340°〜350°",
                reason="右乳房で対側乳房への通過を抑える候補",
                caution="同側肺・肝臓・対側乳房線量を確認")
        else:
            add(1, "Bilateral Partial Arc", min(2, max_arcs),
                arc_text(210, 330, "CW"),
                arc_text(30, 150, "CCW") if max_arcs >= 2 else "",
                reason="両側・中央病変の候補",
                caution="低線量拡散が増える可能性")

    # 頭頸部
    elif site == "頭頸部":
        add(1, "Full Arc", min(2, max_arcs),
            arc_text(181, 179, "CW"),
            arc_text(179, 181, "CCW") if max_arcs >= 2 else "",
            collimator="15°〜30° / 330°〜345°",
            reason="複数PTV・多数OARに対して変調自由度を確保",
            caution="肩・固定具・寝台・口腔金属を確認")
        if max_arcs >= 3:
            add(2, "3 Arc", 3,
                arc_text(181, 179, "CW"),
                arc_text(179, 181, "CCW"),
                arc_text(210, 150, "CW"),
                collimator="15° / 345° / 30°",
                reason="複雑形状・SIBで自由度を増やす候補",
                caution="MU・治療時間・QA複雑度が増える")
        if laterality in ["右", "左"]:
            add(3, "Asymmetric Partial Arc", min(2, max_arcs),
                arc_text(220 if laterality == "右" else 320, 20 if laterality == "右" else 140, "CW"),
                reason="片側優位病変で対側OARを保護する代替候補",
                caution="標的被覆と脊髄・脳幹線量を再確認")

    # 脳SRT
    elif site == "脳SRT":
        add(1, "Coplanar VMAT", min(2, max_arcs),
            arc_text(181, 179, "CW"),
            arc_text(179, 181, "CCW") if max_arcs >= 2 else "",
            collimator="30° / 330°",
            reason="まず検討する標準的候補",
            caution="小病変では計算グリッド・MLC幅・QAを確認")
        if allow_noncoplanar and max_arcs >= 3:
            add(2, "Non-coplanar VMAT", 3,
                arc_text(181, 179, "CW"),
                "短いArc",
                "短いArc",
                collimator="30° / 330° / 45°",
                couch="0° / ±30°候補",
                reason="線量勾配・正常脳保護を改善できる可能性",
                caution="衝突確認、患者固定、回転精度が必須")

    # 食道・膵臓
    else:
        add(1, "Full Arc", min(2, max_arcs),
            arc_text(181, 179, "CW"),
            arc_text(179, 181, "CCW") if max_arcs >= 2 else "",
            reason="中央部標的で全方向の自由度を確保",
            caution="肺・心臓・腎・消化管など部位別OARを確認")
        add(2, "Posterior-sparing Partial Arc", min(2, max_arcs),
            arc_text(210, 150, "CW"),
            arc_text(150, 210, "CCW") if max_arcs >= 2 else "",
            reason="特定方向のOAR通過を減らす代替候補",
            caution="実際の標的位置とBEVで角度を調整")

    # 位置補正コメント
    position_note = []
    if ap_position == "前方":
        position_note.append("前方標的：後方通過を増やし過ぎない")
    elif ap_position == "後方":
        position_note.append("後方標的：脊髄・椎体方向の通過に注意")
    if si_position == "上方":
        position_note.append("上方標的：肩・顎・固定具との衝突を確認")
    elif si_position == "下方":
        position_note.append("下方標的：大腿・寝台・固定具との干渉を確認")
    if depth == "浅い":
        position_note.append("浅在標的：皮膚線量・ビルドアップを確認")
    if avoid_side != "なし":
        position_note.append(f"{avoid_side}方向のOAR通過を抑える")
    if position_note:
        for row in rows:
            row["注意点"] = f"{row['注意点']}／{'、'.join(position_note)}"

    return pd.DataFrame(rows)


# =========================================================
# UI
# =========================================================
tab1, tab2, tab3, tab4 = st.tabs(["⚙️ Optimize", "🌀 Beam", "🛠️ 修正案", "💾 症例"])


# =========================================================
# TAB 1: Optimize
# =========================================================
with tab1:
    left, right = st.columns([1, 1])

    with left:
        st.subheader("1. 基本条件")
        site = st.selectbox("部位", list(SITE_OARS.keys()), key="opt_site")
        tps = st.selectbox("TPS", ["Precision", "RayStation"], key="opt_tps")
        total_dose = st.number_input(
            "総線量（Gy）",
            min_value=1.0,
            max_value=100.0,
            value=78.0 if site == "前立腺" else 60.0,
            step=0.1,
            key="opt_dose",
        )
        fractions = st.number_input(
            "分割回数",
            min_value=1,
            max_value=50,
            value=39 if site == "前立腺" else 30,
            step=1,
            key="opt_fx",
        )
        coverage_pct = st.slider("PTV Min DVHの線量割合（%）", 90, 100, 95, key="opt_cov")
        hotspot_pct = st.slider("PTV Max Doseの初期上限（%）", 100, 115, 107, key="opt_hot")
        ring_strength = st.select_slider(
            "Ring制約の強さ",
            options=["弱め", "標準", "強め"],
            value="標準",
            key="opt_ring",
        )

    with right:
        st.subheader("2. PTVとOARの重複率")
        overlaps: Dict[str, float] = {}
        for roi in SITE_OARS[site]:
            overlaps[roi] = st.slider(
                f"{roi} とPTVの重複率（%）",
                0,
                50,
                0,
                key=f"overlap_{site}_{roi}",
            )

    st.info(
        f"1回線量：**{total_dose / fractions:.2f} Gy/fx**　"
        f"総線量：**{total_dose:.1f} Gy / {fractions} fx**"
    )

    if st.button("Optimize初期条件を算出", type="primary", use_container_width=True):
        objectives = build_ptv_objectives(
            total_dose, tps, float(coverage_pct), float(hotspot_pct)
        )
        objectives += build_site_objectives(
            site, total_dose, tps, overlaps, ring_strength
        )
        df = pd.DataFrame([
            {
                "ROI": x.roi,
                "Objective": x.objective,
                "Dose (Gy)": x.dose_gy,
                "Volume (%)": "" if x.volume_pct is None else x.volume_pct,
                "Weight": x.weight,
                "Priority": x.priority,
                "注意点": x.note,
            }
            for x in objectives
        ])
        st.session_state["opt_df"] = df
        st.session_state["case_meta"] = {
            "部位": site,
            "TPS": tps,
            "総線量_Gy": float(total_dose),
            "分割回数": int(fractions),
            "1回線量_Gy": float(total_dose / fractions),
            "PTV_MinDVH割合_pct": int(coverage_pct),
            "PTV_MaxDose割合_pct": int(hotspot_pct),
            "Ring強度": ring_strength,
            "更新日時": datetime.now().isoformat(timespec="seconds"),
        }

    if "opt_df" in st.session_state:
        st.subheader("3. 推奨初期設定候補")
        opt_df = st.session_state["opt_df"]
        mobile_cols = ["ROI", "Objective", "Dose (Gy)", "Weight", "Priority"]
        st.dataframe(opt_df[mobile_cols], use_container_width=True, hide_index=True)
        with st.expander("注意点を含む詳細表"):
            st.dataframe(opt_df, use_container_width=True, hide_index=True)
        csv = st.session_state["opt_df"].to_csv(index=False).encode("utf-8-sig")
        st.download_button(
            "Optimize条件をCSV保存",
            csv,
            "Optimize初期条件.csv",
            "text/csv",
            use_container_width=True,
        )


# =========================================================
# TAB 2: Beam / Arc
# =========================================================
with tab2:
    st.subheader("1. 標的位置と制約条件")

    with st.expander("① 標的の位置", expanded=True):
        beam_site = st.selectbox("治療部位", list(SITE_OARS.keys()), key="beam_site")
        bc1, bc2 = st.columns(2)
        with bc1:
            laterality = st.selectbox("左右位置", ["中央", "右", "左"], key="beam_lat")
            ap_position = st.selectbox("前後位置", ["中央", "前方", "後方"], key="beam_ap")
        with bc2:
            si_position = st.selectbox("頭尾方向", ["中央", "上方", "下方"], key="beam_si")
            depth = st.selectbox("標的の深さ", ["浅い", "中間", "深い"], index=1, key="beam_depth")

    with st.expander("② 回避・装置条件", expanded=True):
        avoid_side = st.selectbox(
            "特に避けたい方向",
            ["なし", "右側", "左側", "前方", "後方"],
            key="beam_avoid",
        )
        metal = st.selectbox(
            "人工股関節・金属",
            ["なし", "左人工股関節", "右人工股関節", "両側人工股関節", "その他金属"],
            key="beam_metal",
        )
        max_arcs = st.slider("使用可能な最大Arc数", 1, 3, 2, key="beam_maxarc")
        allow_noncoplanar = st.checkbox("Non-coplanar候補を許可", key="beam_nonco")

    st.caption(
        "角度は一般的な初期候補です。IEC角度定義、装置仕様、患者体位、寝台、固定具、"
        "衝突範囲、BEV、実際のOAR位置に合わせて修正してください。"
    )

    if st.button("Beam・Arc候補を算出", type="primary", use_container_width=True):
        beam_df = build_beam_candidates(
            site=beam_site,
            laterality=laterality,
            ap_position=ap_position,
            si_position=si_position,
            depth=depth,
            avoid_side=avoid_side,
            metal=metal,
            max_arcs=max_arcs,
            allow_noncoplanar=allow_noncoplanar,
        )
        st.session_state["beam_df"] = beam_df
        st.session_state["beam_meta"] = {
            "治療部位": beam_site,
            "左右位置": laterality,
            "前後位置": ap_position,
            "頭尾方向": si_position,
            "標的深さ": depth,
            "避けたい方向": avoid_side,
            "金属": metal,
            "最大Arc数": int(max_arcs),
            "Non_coplanar許可": bool(allow_noncoplanar),
            "更新日時": datetime.now().isoformat(timespec="seconds"),
        }

    if "beam_df" in st.session_state:
        st.subheader("2. Beam・Arc候補")
        beam_df = st.session_state["beam_df"]
        mobile_cols = ["順位", "照射法", "Arc数", "Arc 1", "Arc 2", "Collimator候補"]
        st.dataframe(beam_df[mobile_cols], use_container_width=True, hide_index=True)
        with st.expander("候補理由・注意点を含む詳細表"):
            st.dataframe(beam_df, use_container_width=True, hide_index=True)

        st.subheader("3. 最終決定前の確認")
        st.markdown(
            """
- Beam's eye viewでPTVとOARの重なりを確認  
- 対側肺・対側乳房・心臓などへの低線量通過を確認  
- 人工股関節・歯科金属・固定具・寝台の通過を確認  
- ガントリ・寝台・患者・固定具の衝突を実機または施設手順で確認  
- Full ArcとPartial Arcを比較し、DVH・線量分布・MU・治療時間・患者QAで決定  
- Non-coplanarは装置精度、固定精度、衝突リスク、治療時間を含めて判断  
            """
        )

        beam_csv = st.session_state["beam_df"].to_csv(index=False).encode("utf-8-sig")
        st.download_button(
            "Beam・Arc候補をCSV保存",
            beam_csv,
            "Beam_Arc候補.csv",
            "text/csv",
            use_container_width=True,
        )



with tab3:
    st.subheader("1. 計算結果を入力")

    result_site = st.selectbox(
        "部位",
        ["前立腺", "頭頸部", "肺（通常分割）", "肺SBRT", "乳房", "脳SRT", "骨盤", "食道", "膵臓"],
        key="review_site",
    )

    result_rx = st.number_input(
        "処方線量（Gy）", 1.0, 100.0,
        78.0 if result_site == "前立腺" else 60.0,
        0.1, key="review_rx"
    )

    c1, c2 = st.columns(2)
    with c1:
        ptv_d95 = st.number_input("PTV D95（Gy）", 0.0, 120.0, float(round(result_rx * 0.95, 2)), 0.1)
        ptv_d98 = st.number_input("PTV D98（Gy）", 0.0, 120.0, float(round(result_rx * 0.90, 2)), 0.1)
        ptv_d2 = st.number_input("PTV D2（Gy）", 0.0, 130.0, float(round(result_rx * 1.05, 2)), 0.1)
        mu_value = st.number_input("計画MU", 0.0, 10000.0, 600.0, 10.0)
        mu_ref = st.number_input("施設内MU基準値（不明なら0）", 0.0, 10000.0, 0.0, 10.0)

    with c2:
        d95_goal_pct = st.number_input("D95目標（処方線量比%）", 80.0, 105.0, 95.0, 0.5)
        d98_goal_pct = st.number_input("D98目標（処方線量比%）", 80.0, 105.0, 90.0, 0.5)
        d2_limit_pct = st.number_input("D2上限（処方線量比%）", 100.0, 120.0, 107.0, 0.5)

    metric_defaults = {
        "前立腺": [("Rectum V70 (%)", 20.0), ("Rectum V60 (%)", 35.0), ("Bladder V65 (%)", 25.0)],
        "頭頸部": [("Spinal Cord Dmax (Gy)", 45.0), ("Brainstem Dmax (Gy)", 54.0), ("Parotid Mean (Gy)", 26.0)],
        "肺（通常分割）": [("Lung V20 (%)", 30.0), ("Mean Lung Dose (Gy)", 20.0), ("Spinal Cord Dmax (Gy)", 45.0)],
        "肺SBRT": [("Lung V20 (%)", 10.0), ("Mean Lung Dose (Gy)", 8.0), ("Spinal Cord Dmax (Gy)", 18.0), ("Chest Wall Dmax (Gy)", 40.0)],
        "乳房": [("Ipsilateral Lung V20 (%)", 20.0), ("Heart Mean (Gy)", 4.0), ("Contralateral Breast Dmax (Gy)", 3.0)],
        "脳SRT": [("Brainstem Dmax (Gy)", 18.0), ("Optic Chiasm Dmax (Gy)", 12.0), ("Normal Brain V12 (cc)", 10.0)],
        "骨盤": [("Rectum V60 (%)", 35.0), ("Bladder V60 (%)", 35.0), ("Bowel Dmax (Gy)", 50.0)],
        "食道": [("Lung V20 (%)", 30.0), ("Spinal Cord Dmax (Gy)", 45.0), ("Heart V40 (%)", 30.0)],
        "膵臓": [("Duodenum Dmax (Gy)", 50.0), ("Stomach Dmax (Gy)", 50.0), ("Kidney Mean (Gy)", 18.0)],
    }

    st.markdown("### OAR計算結果と施設上限")
    oar_values = {}
    oar_limits = {}
    for metric, default_limit in metric_defaults[result_site]:
        a, b = st.columns(2)
        with a:
            oar_values[metric] = st.number_input(
                f"{metric}：計算結果", 0.0, 200.0, 0.0, 0.1,
                key=f"val_{result_site}_{metric}"
            )
        with b:
            oar_limits[metric] = st.number_input(
                f"{metric}：施設上限", 0.0, 200.0, float(default_limit), 0.1,
                key=f"lim_{result_site}_{metric}"
            )

    st.info("施設上限は必ず施設プロトコル・分割法に合わせて入力し直してください。")

    if st.button("修正案を算出", type="primary", use_container_width=True):
        rows = []

        def add(category, metric, value, target, status, suggestions):
            rows.append({
                "分類": category,
                "評価項目": metric,
                "計算結果": value,
                "目標・上限": target,
                "判定": status,
                "修正候補": "／".join(suggestions),
            })

        d95_goal = result_rx * d95_goal_pct / 100
        d98_goal = result_rx * d98_goal_pct / 100
        d2_limit = result_rx * d2_limit_pct / 100

        if ptv_d95 < d95_goal:
            add("PTV", "D95", ptv_d95, f"≥ {d95_goal:.2f} Gy", "未達", [
                "Min DVHのDoseまたはWeightを少し上げる",
                "OAR制約が過剰でないか確認",
                "Ring 1が強すぎないか確認",
                "改善しなければArc数・Beam方向・Collimator角度を見直す",
            ])
        else:
            add("PTV", "D95", ptv_d95, f"≥ {d95_goal:.2f} Gy", "達成", ["現状維持"])

        if ptv_d98 < d98_goal:
            add("PTV", "D98", ptv_d98, f"≥ {d98_goal:.2f} Gy", "未達", [
                "Cold Spot位置を3断面で確認",
                "Min DVHまたはMin EUDを段階的に強化",
                "Overlap ROIまたはminus PTV ROIを検討",
            ])
        else:
            add("PTV", "D98", ptv_d98, f"≥ {d98_goal:.2f} Gy", "達成", ["現状維持"])

        if ptv_d2 > d2_limit:
            add("PTV", "D2", ptv_d2, f"≤ {d2_limit:.2f} Gy", "超過", [
                "Uniform Doseを強化",
                "Max Doseを追加または強化",
                "PTV外Hot SpotならBody-PTVやRing 1を調整",
            ])
        else:
            add("PTV", "D2", ptv_d2, f"≤ {d2_limit:.2f} Gy", "達成", ["現状維持"])

        for metric, value in oar_values.items():
            limit = oar_limits[metric]
            if value > limit:
                suggestions = [
                    f"{metric}に対応するMax DVH・Max Dose・Max EUDを少し強化",
                    "PTVとの重複率と重複位置を確認",
                    "minus PTV ROIまたはOverlap ROIを検討",
                    "一度に1～2項目だけ変更して再最適化",
                ]
                if result_site in ["前立腺", "骨盤"] and "Rectum" in metric:
                    suggestions += ["Rectum高線量域から優先して修正", "Rectum-PTVの使用を検討"]
                if result_site in ["肺（通常分割）", "肺SBRT"] and "Lung" in metric:
                    suggestions += ["対側肺を通りにくいPartial Arcと比較", "外側Ringで中低線量域を調整"]
                if result_site == "乳房" and "Heart" in metric:
                    suggestions += ["Tangential Partial Arc範囲を見直す", "心臓方向の通過を減らす"]
                if result_site == "頭頸部" and ("Spinal" in metric or "Brainstem" in metric):
                    suggestions += ["Serial OARとしてMax DoseのPriorityを上げる"]
                add("OAR", metric, value, f"≤ {limit:.2f}", "超過", suggestions)
            else:
                add("OAR", metric, value, f"≤ {limit:.2f}", "達成", ["現状維持"])

        if mu_ref > 0 and mu_value > mu_ref * 1.25:
            add("Deliverability", "MU", mu_value, f"目安 ≤ {mu_ref * 1.25:.0f}", "高値", [
                "重複・不要なObjectiveを整理",
                "極端に高いWeightを見直す",
                "MLC複雑度と患者QAを確認",
            ])
        else:
            add("Deliverability", "MU", mu_value, "施設基準で評価", "確認", [
                "同部位の施設内基準プランと比較",
                "MLC複雑度と患者QAを確認",
            ])

        st.session_state["review_df"] = pd.DataFrame(rows)
        st.session_state["review_meta"] = {
            "部位": result_site,
            "処方線量_Gy": float(result_rx),
            "PTV_D95_Gy": float(ptv_d95),
            "PTV_D98_Gy": float(ptv_d98),
            "PTV_D2_Gy": float(ptv_d2),
            "計画MU": float(mu_value),
            "施設MU基準": float(mu_ref),
            "更新日時": datetime.now().isoformat(timespec="seconds"),
        }

    if "review_df" in st.session_state:
        st.subheader("2. 判定と修正候補")
        review_df = st.session_state["review_df"]
        mobile_review_cols = ["分類", "評価項目", "計算結果", "目標・上限", "判定"]
        st.dataframe(review_df[mobile_review_cols], use_container_width=True, hide_index=True)
        with st.expander("修正候補の詳細"):
            for _, row in review_df.iterrows():
                icon = "✅" if row["判定"] == "達成" else "⚠️"
                st.markdown(
                    f"**{icon} {row['評価項目']}｜{row['判定']}**  \\n"
                    f"{row['修正候補']}"
                )

        # Plan Score（教育用の簡易採点）
        penalty_map = {"未達": 15, "超過": 15, "高値": 10, "確認": 2, "達成": 0}
        penalties = review_df["判定"].map(penalty_map).fillna(0).sum()
        plan_score = int(max(0, min(100, 100 - penalties)))
        st.session_state["plan_score"] = plan_score

        st.subheader("3. Plan Score")
        st.metric("簡易プランスコア", f"{plan_score} / 100")
        if plan_score >= 90:
            st.success("入力基準上は良好です。線量分布、MU、MLC複雑度、患者QAを確認してください。")
        elif plan_score >= 70:
            st.warning("改善候補があります。優先度の高い項目から1～2項目ずつ再最適化してください。")
        else:
            st.error("未達項目が複数あります。ROI、Beam配置、Objective競合を含めて見直してください。")

        csv = review_df.to_csv(index=False).encode("utf-8-sig")
        st.download_button(
            "修正案をCSV保存",
            csv,
            "計算結果_修正案.csv",
            "text/csv",
            use_container_width=True,
        )



# =========================================================
# TAB 4: 症例保存・呼び出し・統合出力
# =========================================================
def dataframe_records(key: str):
    value = st.session_state.get(key)
    if isinstance(value, pd.DataFrame):
        return value.to_dict(orient="records")
    return []


def build_case_payload(case_name: str, memo: str) -> dict:
    return {
        "app": "VMAT Plan Assistant",
        "version": "3.0",
        "症例名": case_name,
        "メモ": memo,
        "保存日時": datetime.now().isoformat(timespec="seconds"),
        "case_meta": st.session_state.get("case_meta", {}),
        "beam_meta": st.session_state.get("beam_meta", {}),
        "review_meta": st.session_state.get("review_meta", {}),
        "plan_score": st.session_state.get("plan_score"),
        "optimize_results": dataframe_records("opt_df"),
        "beam_results": dataframe_records("beam_df"),
        "review_results": dataframe_records("review_df"),
    }


def make_excel_bytes(payload: dict) -> bytes:
    output = io.BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        summary_rows = [
            {"項目": "症例名", "内容": payload.get("症例名", "")},
            {"項目": "メモ", "内容": payload.get("メモ", "")},
            {"項目": "保存日時", "内容": payload.get("保存日時", "")},
            {"項目": "Plan Score", "内容": payload.get("plan_score", "")},
        ]
        for group_name in ["case_meta", "beam_meta", "review_meta"]:
            for key, value in payload.get(group_name, {}).items():
                summary_rows.append({"項目": f"{group_name}.{key}", "内容": value})

        pd.DataFrame(summary_rows).to_excel(writer, sheet_name="症例概要", index=False)

        for key, sheet in [
            ("optimize_results", "Optimize条件"),
            ("beam_results", "Beam候補"),
            ("review_results", "修正案"),
        ]:
            records = payload.get(key, [])
            if records:
                pd.DataFrame(records).to_excel(writer, sheet_name=sheet, index=False)

    output.seek(0)
    return output.getvalue()


with tab4:
    st.subheader("症例保存・呼び出し")

    case_name = st.text_input(
        "症例名（患者氏名・患者IDは入力しないでください）",
        value=st.session_state.get("case_name", ""),
        placeholder="例：前立腺_78Gy_練習症例",
        key="case_name",
    )
    memo = st.text_area(
        "メモ",
        value=st.session_state.get("case_memo", ""),
        placeholder="例：Rectumとの重複が大きい。人工股関節なし。",
        key="case_memo",
    )

    available = []
    if "opt_df" in st.session_state:
        available.append("Optimize条件")
    if "beam_df" in st.session_state:
        available.append("Beam候補")
    if "review_df" in st.session_state:
        available.append("修正案・Plan Score")

    if available:
        st.success("保存対象：" + "、".join(available))
    else:
        st.info("各タブで計算すると、ここから症例データを保存できます。")

    payload = build_case_payload(case_name, memo)

    json_bytes = json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")
    safe_name = case_name.strip().replace("/", "_").replace("\\\\", "_") or "VMAT症例"

    st.download_button(
        "症例をJSON保存",
        data=json_bytes,
        file_name=f"{safe_name}.json",
        mime="application/json",
        use_container_width=True,
        disabled=not bool(available),
    )

    try:
        excel_bytes = make_excel_bytes(payload)
        st.download_button(
            "症例レポートをExcel保存",
            data=excel_bytes,
            file_name=f"{safe_name}_レポート.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            use_container_width=True,
            disabled=not bool(available),
        )
    except ImportError:
        st.warning("Excel出力には openpyxl が必要です。requirements.txtへ追加してください。")

    st.divider()
    st.subheader("保存済み症例を呼び出す")

    uploaded_case = st.file_uploader(
        "このアプリで保存したJSONファイルを選択",
        type=["json"],
        key="case_loader",
    )

    if uploaded_case is not None:
        try:
            loaded = json.loads(uploaded_case.getvalue().decode("utf-8"))
            st.session_state["loaded_case"] = loaded
            st.success(f"読み込み完了：{loaded.get('症例名', '名称なし')}")

            overview = pd.DataFrame([
                {"項目": "症例名", "内容": loaded.get("症例名", "")},
                {"項目": "保存日時", "内容": loaded.get("保存日時", "")},
                {"項目": "Plan Score", "内容": loaded.get("plan_score", "")},
                {"項目": "メモ", "内容": loaded.get("メモ", "")},
            ])
            st.dataframe(overview, use_container_width=True, hide_index=True)

            if st.button("読み込んだ結果をアプリへ復元", use_container_width=True):
                if loaded.get("optimize_results"):
                    st.session_state["opt_df"] = pd.DataFrame(loaded["optimize_results"])
                if loaded.get("beam_results"):
                    st.session_state["beam_df"] = pd.DataFrame(loaded["beam_results"])
                if loaded.get("review_results"):
                    st.session_state["review_df"] = pd.DataFrame(loaded["review_results"])
                st.session_state["case_meta"] = loaded.get("case_meta", {})
                st.session_state["beam_meta"] = loaded.get("beam_meta", {})
                st.session_state["review_meta"] = loaded.get("review_meta", {})
                st.session_state["plan_score"] = loaded.get("plan_score")
                st.success("計算結果を復元しました。各タブで確認できます。")
                st.rerun()

            for key, label in [
                ("optimize_results", "Optimize条件"),
                ("beam_results", "Beam候補"),
                ("review_results", "修正案"),
            ]:
                if loaded.get(key):
                    with st.expander(label):
                        st.dataframe(pd.DataFrame(loaded[key]), use_container_width=True, hide_index=True)

        except (UnicodeDecodeError, json.JSONDecodeError, TypeError) as exc:
            st.error(f"JSONファイルを読み込めませんでした：{exc}")

    st.caption(
        "症例保存は患者情報を含めない運用を前提としています。"
        "公開環境では患者名、患者ID、生年月日、CT画像などを保存・入力しないでください。"
    )


st.divider()
st.error(
    "本アプリの提案値をそのまま臨床使用しないでください。"
    "特にBeam角度・Arc範囲・Non-coplanar・人工股関節回避は、"
    "実際のCT、BEV、衝突確認、線量計算、DVH、QAによる検証が必須です。"
)
