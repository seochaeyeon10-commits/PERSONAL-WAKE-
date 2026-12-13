import re
import unicodedata
import numpy as np
import pandas as pd
import streamlit as st
from scipy.signal import butter, sosfiltfilt, welch


# ============================================================
# C VERSION
# B-style EEG analysis engine + A-style simple result UI
# ============================================================

st.set_page_config(
    page_title="PERSONAL WAKE!",
    page_icon="🧠",
    layout="wide",
)

st.title("PERSONAL WAKE!")
st.markdown(
    "졸림 상태의 **공통 Baseline EEG**와 6가지 각성요인 후 EEG를 비교하여 "
    "개인별 각성 방향의 EEG 변화를 탐색합니다."
)
st.subheader("EEG 각성요인 분석")

# 분석 설정은 사이드바가 아닌 메인 화면에서 입력합니다.
set1, set2 = st.columns(2)
with set1:
    sampling_rate = st.number_input(
        "Sampling Rate (Hz)", min_value=64, max_value=4096, value=256, step=1
    )
with set2:
    analysis_seconds = st.number_input(
        "분석 시간 (초)", min_value=10.0, max_value=600.0, value=180.0, step=10.0
    )

# C버전 분석 방식에서 사용하는 내부 Epoch 길이. 사용자 설정 항목으로 노출하지 않습니다.
EPOCH_SECONDS = 2.0
EPOCH_MAD_MULTIPLIER = 3.0
epoch_seconds = EPOCH_SECONDS
epoch_mad_multiplier = EPOCH_MAD_MULTIPLIER



# ============================================================
# Constants
# ============================================================

# DAT 구조 (2026-12-13 수정)
# - 헤더 16384바이트 뒤에 1초 단위 record가 이어짐
# - record 하나 = 32채널 x 256샘플 x 2바이트(int16) = 16384바이트
# - record 안에서는 채널별로 256샘플씩 연속 저장 (CH01 256개 -> CH02 256개 -> ...)
# - CH03, CH04는 기록되지 않는 빈 채널이라 분석에서 제외
DATA_OFFSET = 16384
CHANNELS = 32
RECORD_SAMPLES = 256
BYTES_PER_SAMPLE = 2
DTYPE = "<i2"
EMPTY_CHANNELS = (2, 3)  # 0부터 센 번호: CH03, CH04
USED_CHANNEL_NUMBERS = [c + 1 for c in range(CHANNELS) if c not in EMPTY_CHANNELS]
N_USED_CHANNELS = len(USED_CHANNEL_NUMBERS)

FACTORS = [
    "박하사탕 먹기",
    "카페인 섭취",
    "차가운 얼음팩 접촉",
    "시끄러운 음악 청취",
    "꼬집기",
    "5분 수면",
]

BANDS = {
    "Delta": (0.5, 4.0),
    "Theta": (4.0, 8.0),
    "Alpha": (8.0, 13.0),
    "Beta": (13.0, 30.0),
}


# ============================================================
# DAT reader
# ============================================================

def read_dat(uploaded_file):
    raw = uploaded_file.getvalue()

    if len(raw) <= DATA_OFFSET:
        return None, "파일 크기가 너무 작습니다."

    record_bytes = CHANNELS * RECORD_SAMPLES * BYTES_PER_SAMPLE
    n_records = (len(raw) - DATA_OFFSET) // record_bytes

    if n_records <= 0:
        return None, "유효한 EEG record를 찾지 못했습니다."

    try:
        blocks = np.frombuffer(
            raw[DATA_OFFSET:DATA_OFFSET + n_records * record_bytes],
            dtype=DTYPE
        ).reshape(n_records, CHANNELS, RECORD_SAMPLES)
        # (record, 채널, 샘플) -> (채널, 전체 샘플)
        eeg = blocks.transpose(1, 0, 2).reshape(CHANNELS, -1)
    except Exception as exc:
        return None, f"DAT 구조를 읽지 못했습니다: {exc}"

    eeg = np.delete(eeg, EMPTY_CHANNELS, axis=0)

    return eeg.astype(np.float64), None


# ============================================================
# Window
# ============================================================

def select_analysis_window(eeg, fs, duration_sec):
    target_samples = int(round(duration_sec * fs))

    if eeg.shape[1] < target_samples:
        actual_seconds = eeg.shape[1] / fs
        return None, (
            f"데이터가 부족합니다. 필요한 시간: {duration_sec:.1f}초, "
            f"실제: {actual_seconds:.1f}초"
        )

    return eeg[:, :target_samples], None


# ============================================================
# Spectral analysis
# ============================================================

def band_power(freqs, psd, low, high):
    mask = (freqs >= low) & (freqs < high)

    if np.sum(mask) < 2:
        return np.zeros(psd.shape[0], dtype=float)

    return np.trapezoid(
        psd[:, mask],
        freqs[mask],
        axis=1
    )


def analyze_eeg(eeg, fs, epoch_sec):
    if fs / 2.0 <= 30:
        raise ValueError("Sampling Rate가 너무 낮습니다.")

    if eeg.shape[0] != N_USED_CHANNELS:
        raise ValueError(
            f"채널 수가 {N_USED_CHANNELS}개가 아닙니다. 현재 {eeg.shape[0]}개입니다."
        )

    sos = butter(
        4,
        [0.5, 30.0],
        btype="bandpass",
        fs=fs,
        output="sos",
    )

    filtered = sosfiltfilt(
        sos,
        eeg,
        axis=1
    )

    epoch_samples = int(round(fs * epoch_sec))
    n_epochs = filtered.shape[1] // epoch_samples

    if n_epochs == 0:
        raise ValueError("분석할 Epoch가 없습니다.")

    rows = []

    for i in range(n_epochs):
        start = i * epoch_samples
        end = start + epoch_samples
        epoch = filtered[:, start:end]

        channel_sd = np.std(epoch, axis=1)
        epoch_sd = float(np.median(channel_sd))
        flat_channels = int(np.sum(channel_sd < 1e-8))

        nperseg = min(
            epoch_samples,
            max(8, int(fs * 2))
        )

        freqs, psd = welch(
            epoch,
            fs=fs,
            nperseg=nperseg,
            axis=1,
            detrend="constant",
        )

        absolute = {}

        for band_name, (low, high) in BANDS.items():
            absolute[band_name] = band_power(
                freqs,
                psd,
                low,
                high
            )

        total_power = band_power(
            freqs,
            psd,
            0.5,
            30.0
        )

        abs_med = {
            band: float(np.median(values))
            for band, values in absolute.items()
        }

        total_med = float(np.median(total_power))

        relative = {
            band: (
                abs_med[band] / (total_med + 1e-12) * 100.0
            )
            for band in BANDS
        }

        beta_theta = (
            abs_med["Beta"]
            / (abs_med["Theta"] + 1e-12)
        )

        theta_alpha = (
            abs_med["Theta"]
            / (abs_med["Alpha"] + 1e-12)
        )

        row = {
            "Epoch": i + 1,
            "Start Time (sec)": start / fs,
            "Delta Power": abs_med["Delta"],
            "Theta Power": abs_med["Theta"],
            "Alpha Power": abs_med["Alpha"],
            "Beta Power": abs_med["Beta"],
            "Relative Delta (%)": relative["Delta"],
            "Relative Theta (%)": relative["Theta"],
            "Relative Alpha (%)": relative["Alpha"],
            "Relative Beta (%)": relative["Beta"],
            "Beta/Theta": beta_theta,
            "Theta/Alpha": theta_alpha,
            "Epoch SD": epoch_sd,
            "Flat Channels": flat_channels,
        }

        for idx, ch_no in enumerate(USED_CHANNEL_NUMBERS):
            row[f"CH{ch_no:02d} SD"] = float(channel_sd[idx])

        rows.append(row)

    return pd.DataFrame(rows)


# ============================================================
# Artifact QC
# ============================================================

def remove_artifacts(df, mad_multiplier):
    if df.empty:
        return df.copy(), np.nan, 0

    sd = df["Epoch SD"].astype(float)
    median = float(sd.median())
    mad = float((sd - median).abs().median())

    if mad > 0:
        threshold = (
            median
            + mad_multiplier * 1.4826 * mad
        )
    else:
        threshold = (
            median * 3.0
            if median > 0
            else np.inf
        )

    valid_mask = (
        (df["Epoch SD"] <= threshold)
        & (df["Flat Channels"] == 0)
    )

    return (
        df.loc[valid_mask].copy(),
        threshold,
        int((~valid_mask).sum()),
    )


# ============================================================
# Summary
# ============================================================

def summarize_eeg(df):
    columns = [
        "Delta Power",
        "Theta Power",
        "Alpha Power",
        "Beta Power",
        "Relative Delta (%)",
        "Relative Theta (%)",
        "Relative Alpha (%)",
        "Relative Beta (%)",
        "Beta/Theta",
        "Theta/Alpha",
    ]

    return {
        col: float(df[col].median())
        for col in columns
    }


def symmetric_change(baseline, post):
    denominator = abs(baseline) + abs(post)

    if denominator <= 1e-12:
        return 0.0

    return (
        (post - baseline)
        / denominator
        * 200.0
    )


# ============================================================
# Folder matching
# ============================================================

FILE_ALIASES = {
    "Baseline": [
        ("baseline", 12),
        ("base", 7),
        ("기준", 10),
        ("공통", 9),
        ("before", 7),
        ("pre", 4),
        ("drowsy", 6),
        ("sleepy", 6),
        ("졸림", 5),
    ],
    "박하사탕 먹기": [
        ("박하사탕", 12),
        ("박하", 10),
        ("mint", 10),
        ("menthol", 9),
        ("peppermint", 10),
    ],
    "카페인 섭취": [
        ("카페인", 12),
        ("caffeine", 12),
        ("coffee", 7),
        ("커피", 7),
    ],
    "차가운 얼음팩 접촉": [
        ("얼음팩", 12),
        ("icepack", 12),
        ("ice_pack", 12),
        ("coldpack", 10),
        ("cold_pack", 10),
        ("얼음", 8),
        ("차가운얼음팩", 12),
    ],
    "시끄러운 음악 청취": [
        ("시끄러운음악", 12),
        ("음악", 9),
        ("music", 10),
        ("loudmusic", 12),
        ("loud_music", 12),
        ("loud", 5),
    ],
    "꼬집기": [
        ("꼬집", 12),
        ("pinch", 12),
        ("pinching", 12),
    ],
    "5분 수면": [
        ("5분수면", 12),
        ("5분", 11),
        ("낮잠", 12),
        ("nap", 12),
        ("fiveminutesleep", 10),
        ("5minsleep", 10),
        ("5_min_sleep", 10),
    ],
}


def normalize_filename(name):
    # 맥에서 올린 한글 파일명은 자모가 분리된 형태(NFD)라서 합친 형태(NFC)로 바꿔서 비교
    path_text = unicodedata.normalize("NFC", str(name)).replace("\\", "/").lower()
    path_text = re.sub(r"\.dat$", "", path_text)
    return re.sub(
        r"[\s\-_.()\[\]{}/]+",
        "",
        path_text
    )


def filename_match_score(filename, target):
    normalized = normalize_filename(filename)
    raw_path = unicodedata.normalize("NFC", str(filename)).replace("\\", "/")
    parts = [p for p in raw_path.split("/") if p]
    parent = parts[-2].lower() if len(parts) >= 2 else ""
    parent_n = re.sub(
        r"[\s\-_.()\[\]{}]+",
        "",
        parent
    )

    score = 0
    hits = []

    for alias, weight in FILE_ALIASES.get(target, []):
        alias_n = re.sub(
            r"[\s\-_.()\[\]{}]+",
            "",
            alias.lower()
        )

        if alias_n and alias_n in normalized:
            score += weight

            if alias_n in parent_n:
                score += 20

            hits.append(alias)

    return score, hits


def auto_match_dat_files(uploaded_files):
    targets = ["Baseline"] + FACTORS
    candidates = []

    for file_index, uploaded in enumerate(uploaded_files):
        for target in targets:
            score, hits = filename_match_score(
                uploaded.name,
                target
            )

            if score > 0:
                candidates.append(
                    (score, file_index, target, hits)
                )

    candidates.sort(
        key=lambda x: (-x[0], x[1], x[2])
    )

    used_files = set()
    used_targets = set()
    assignments = {}
    evidence = {}

    for score, file_index, target, hits in candidates:
        if file_index in used_files or target in used_targets:
            continue

        assignments[target] = uploaded_files[file_index]
        evidence[target] = {
            "score": score,
            "hits": hits,
        }

        used_files.add(file_index)
        used_targets.add(target)

    return assignments, evidence


# ============================================================
# Upload
# ============================================================

st.subheader("EEG 파일 불러오기")
st.caption("공통 Baseline EEG와 6가지 각성요인 후 EEG의 DAT 파일이 들어 있는 하나의 폴더를 업로드하세요.")

folder_files = []

try:
    folder_files = st.file_uploader(
        "EEG DAT 파일이 들어 있는 폴더 선택",
        accept_multiple_files="directory",
        key="subject_directory",
        help="폴더 안의 DAT 파일을 파일명 기준으로 자동 인식합니다.",
    )

    if folder_files:
        folder_files = [
            f for f in folder_files
            if str(f.name).lower().endswith(".dat")
        ]

except Exception:
    st.warning(
        "폴더 선택을 지원하지 않아 DAT 다중 파일 선택으로 전환합니다."
    )

    folder_files = st.file_uploader(
        "피검자 EEG DAT 파일 전체 선택",
        type=["dat"],
        accept_multiple_files=True,
        key="subject_multi_files",
    )


baseline_file = None
post_files = {
    factor: None
    for factor in FACTORS
}

if folder_files:
    assignments, evidence = auto_match_dat_files(
        folder_files
    )

    by_name = {
        str(f.name): f
        for f in folder_files
    }

    all_names = list(by_name.keys())

    # 자동 인식 결과는 점수 없이 상태만 표시합니다.
    st.markdown("### 파일 인식 상태")
    for target in ["Baseline"] + FACTORS:
        matched = assignments.get(target)
        if matched:
            st.markdown(f"**{target}**　✅ 인식 완료")
        else:
            st.markdown(f"**{target}**　⚠️ 파일을 찾을 수 없음")

    missing = [
        target
        for target in ["Baseline"] + FACTORS
        if target not in assignments
    ]

    if not missing:
        st.success("✅ 모든 EEG 파일이 정상적으로 인식되었습니다.")
    else:
        st.warning("⚠️ 일부 EEG 파일을 인식하지 못했습니다. 파일명을 확인해주세요.")

    # 자동 인식된 파일을 실제 분석 변수에 연결합니다.
    baseline_file = assignments.get("Baseline")
    post_files = {
        factor: assignments.get(factor)
        for factor in FACTORS
    }


def direction_value(value):
    """Display signed change as direction arrow + absolute magnitude."""
    value = float(value)
    if value > 0:
        return f"↑ {abs(value):.2f}%"
    if value < 0:
        return f"↓ {abs(value):.2f}%"
    return "→ 0.00%"


# ============================================================
# Analysis
# ============================================================

st.markdown("---")

if st.button(
    "전체 EEG 분석 시작",
    type="primary",
):
    if baseline_file is None:
        st.warning("Baseline EEG 파일을 업로드하세요.")
        st.stop()

    valid_factors = [
        factor
        for factor in FACTORS
        if post_files[factor] is not None
    ]

    if not valid_factors:
        st.warning(
            "각성요인 후 EEG 파일을 최소 1개 업로드하세요."
        )
        st.stop()

    # ---------------- Baseline ----------------

    baseline_eeg, error = read_dat(
        baseline_file
    )

    if baseline_eeg is None:
        st.error(
            f"Baseline 읽기 실패: {error}"
        )
        st.stop()

    baseline_selected, error = (
        select_analysis_window(
            baseline_eeg,
            sampling_rate,
            analysis_seconds,
        )
    )

    if baseline_selected is None:
        st.error(error)
        st.stop()

    try:
        baseline_df = analyze_eeg(
            baseline_selected,
            sampling_rate,
            epoch_seconds,
        )
    except Exception as exc:
        st.error(
            f"Baseline 분석 실패: {exc}"
        )
        st.stop()

    (
        baseline_valid,
        baseline_threshold,
        baseline_abnormal,
    ) = remove_artifacts(
        baseline_df,
        epoch_mad_multiplier,
    )

    if baseline_valid.empty:
        st.error(
            "Baseline에서 정상 Epoch가 없습니다."
        )
        st.stop()

    baseline_summary = summarize_eeg(
        baseline_valid
    )

    # ---------------- Post conditions ----------------

    result_rows = []
    epoch_frames = []

    progress = st.progress(0)

    for index, factor in enumerate(
        valid_factors
    ):
        eeg, error = read_dat(
            post_files[factor]
        )

        if eeg is None:
            st.error(
                f"{factor}: {error}"
            )
            continue

        selected, error = (
            select_analysis_window(
                eeg,
                sampling_rate,
                analysis_seconds,
            )
        )

        if selected is None:
            st.error(
                f"{factor}: {error}"
            )
            continue

        try:
            post_df = analyze_eeg(
                selected,
                sampling_rate,
                epoch_seconds,
            )
        except Exception as exc:
            st.error(
                f"{factor}: 분석 실패 - {exc}"
            )
            continue

        (
            post_valid,
            threshold,
            abnormal_count,
        ) = remove_artifacts(
            post_df,
            epoch_mad_multiplier,
        )

        if post_valid.empty:
            st.warning(
                f"{factor}: 정상 Epoch가 없습니다."
            )
            continue

        post_summary = summarize_eeg(
            post_valid
        )

        # ------------------------------------------------
        # Main C-version score
        # B-style:
        # 50% Relative Theta decrease
        # + 50% Beta/Theta increase
        # ------------------------------------------------

        theta_change = symmetric_change(
            baseline_summary[
                "Relative Theta (%)"
            ],
            post_summary[
                "Relative Theta (%)"
            ],
        )

        beta_theta_change = symmetric_change(
            baseline_summary[
                "Beta/Theta"
            ],
            post_summary[
                "Beta/Theta"
            ],
        )

        arousal_score = (
            -theta_change * 0.50
            + beta_theta_change * 0.50
        )

        row = {
            "각성요인": factor,

            "Relative Theta 변화 (%)":
                theta_change,

            "Relative Alpha 변화 (%)":
                symmetric_change(
                    baseline_summary[
                        "Relative Alpha (%)"
                    ],
                    post_summary[
                        "Relative Alpha (%)"
                    ],
                ),

            "Relative Beta 변화 (%)":
                symmetric_change(
                    baseline_summary[
                        "Relative Beta (%)"
                    ],
                    post_summary[
                        "Relative Beta (%)"
                    ],
                ),

            "Beta/Theta 변화 (%)":
                beta_theta_change,

            "Theta/Alpha 변화 (%)":
                symmetric_change(
                    baseline_summary[
                        "Theta/Alpha"
                    ],
                    post_summary[
                        "Theta/Alpha"
                    ],
                ),

            "Arousal Score":
                arousal_score,

            "정상 Epoch 비율 (%)":
                len(post_valid)
                / len(post_df)
                * 100.0,

            "이상 Epoch":
                abnormal_count,
        }

        # Absolute power is retained as research detail.
        for band in [
            "Delta",
            "Theta",
            "Alpha",
            "Beta",
        ]:
            row[f"Baseline {band}"] = (
                baseline_summary[
                    f"{band} Power"
                ]
            )
            row[f"Post {band}"] = (
                post_summary[
                    f"{band} Power"
                ]
            )

        result_rows.append(row)

        # Epoch-level data for optional time-course view.
        epoch_export = post_df.copy()
        epoch_export["Condition"] = factor

        epoch_export[
            "Relative Theta 변화율 (%)"
        ] = epoch_export[
            "Relative Theta (%)"
        ].apply(
            lambda x: symmetric_change(
                baseline_summary[
                    "Relative Theta (%)"
                ],
                x,
            )
        )

        epoch_export[
            "Beta/Theta 변화율 (%)"
        ] = epoch_export[
            "Beta/Theta"
        ].apply(
            lambda x: symmetric_change(
                baseline_summary[
                    "Beta/Theta"
                ],
                x,
            )
        )

        epoch_export[
            "Epoch Arousal Score"
        ] = (
            -epoch_export[
                "Relative Theta 변화율 (%)"
            ] * 0.50
            + epoch_export[
                "Beta/Theta 변화율 (%)"
            ] * 0.50
        )

        epoch_export[
            "QC Valid Epoch"
        ] = (
            (epoch_export["Epoch SD"] <= threshold)
            & (epoch_export["Flat Channels"] == 0)
        )

        epoch_frames.append(epoch_export)

        progress.progress(
            (index + 1) / len(valid_factors)
        )

    if not result_rows:
        st.error(
            "분석 가능한 EEG가 없습니다."
        )
        st.stop()

    result_df = pd.DataFrame(
        result_rows
    ).sort_values(
        "Arousal Score",
        ascending=False,
    ).reset_index(drop=True)

    epoch_df = pd.concat(
        epoch_frames,
        ignore_index=True,
    )

    # 분석 결과를 세션에 저장해, 결과 화면의 selectbox를 바꿔도
    # 전체 분석을 다시 실행하지 않고 그래프만 갱신되도록 합니다.
    st.session_state["personal_wake_result_df"] = result_df.copy()
    st.session_state["personal_wake_epoch_df"] = epoch_df.copy()

if "personal_wake_result_df" in st.session_state:
    result_df = st.session_state["personal_wake_result_df"]
    epoch_df = st.session_state["personal_wake_epoch_df"]


    st.success("EEG 분석이 완료되었습니다.")

    best = result_df.iloc[0]

    st.subheader(
        "나만의 졸음 극복 솔루션"
    )

    st.markdown(
        f"""
        <div style="padding: 22px 26px; margin: 10px 0 24px 0; border-radius: 14px; border: 2px solid #d8dee9; text-align: center;">
            <div style="font-size: 20px; font-weight: 600; margin-bottom: 8px;">추천 각성요인</div>
            <div style="font-size: 42px; font-weight: 800; line-height: 1.25;">{best['각성요인']}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Arousal Score",
        f"{best['Arousal Score']:.2f}",
    )

    c2.metric(
        "Relative Theta 변화",
        direction_value(best["Relative Theta 변화 (%)"]),
    )

    c3.metric(
        "Beta/Theta 변화",
        direction_value(best["Beta/Theta 변화 (%)"]),
    )

    c4.metric(
        "정상 Epoch",
        f"{best['정상 Epoch 비율 (%)']:.1f}%",
    )

    st.subheader(
        "각성요인 비교"
    )

    display_cols = [
        "각성요인",
        "Relative Theta 변화 (%)",
        "Relative Alpha 변화 (%)",
        "Relative Beta 변화 (%)",
        "Beta/Theta 변화 (%)",
        "Arousal Score",
        "정상 Epoch 비율 (%)",
    ]

    display_df = result_df[display_cols].copy()
    for col in [
        "Relative Theta 변화 (%)",
        "Relative Alpha 변화 (%)",
        "Relative Beta 변화 (%)",
        "Beta/Theta 변화 (%)",
    ]:
        display_df[col] = display_df[col].map(direction_value)

    st.dataframe(
        display_df.style.format(
            {
                "Arousal Score": "{:.2f}",
                "정상 Epoch 비율 (%)": "{:.1f}",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )

    st.subheader(
        "Arousal Score 비교"
    )

    score_chart = (
        result_df[
            ["각성요인", "Arousal Score"]
        ]
        .set_index("각성요인")
    )

    st.bar_chart(score_chart)

    st.caption(
        "Arousal Score는 기존 EEG 연구에서 졸림·각성과 관련성이 보고된 "
        "Relative Theta와 Beta/Theta의 변화를 동일 가중치(50:50)로 결합해 "
        "PERSONAL WAKE!에서 설계한 개인 비교용 탐색 지표입니다. "
        "임상적으로 검증된 표준 각성도 점수는 아닙니다."
    )

    # ========================================================
    # Optional detail
    # ========================================================

    st.subheader(
        "시간에 따른 EEG 변화"
    )

    selected_condition = st.selectbox(
        "각성요인",
        options=list(
            result_df["각성요인"]
        ),
    )

    metric_label = st.selectbox(
        "지표",
        [
            "Epoch Arousal Score",
            "Relative Theta 변화율 (%)",
            "Beta/Theta 변화율 (%)",
        ],
    )

    valid_only = st.checkbox(
        "정상 Epoch만 표시",
        value=True,
    )

    time_df = epoch_df[
        epoch_df["Condition"]
        == selected_condition
    ].copy()

    if valid_only:
        time_df = time_df[
            time_df["QC Valid Epoch"]
        ]

    if not time_df.empty:
        plot_df = time_df[
            [
                "Start Time (sec)",
                metric_label,
            ]
        ].set_index(
            "Start Time (sec)"
        )

        st.line_chart(
            plot_df,
            use_container_width=True,
        )
    else:
        st.warning(
            "표시할 Epoch가 없습니다."
        )

    st.subheader(
        "데이터 품질"
    )

    qc_summary = (
        result_df[
            [
                "각성요인",
                "정상 Epoch 비율 (%)",
                "이상 Epoch",
            ]
        ]
    )

    st.dataframe(
        qc_summary,
        use_container_width=True,
        hide_index=True,
    )

    st.subheader(
        "전체 분석 결과"
    )

    st.dataframe(
        result_df,
        use_container_width=True,
        hide_index=True,
    )

    # ========================================================
    # Download
    # ========================================================

    csv_data = result_df.to_csv(
        index=False
    ).encode("utf-8-sig")

    st.download_button(
        "결과 CSV 다운로드",
        data=csv_data,
        file_name=(
            "PERSONAL_WAKE_C_version_result.csv"
        ),
        mime="text/csv",
    )
