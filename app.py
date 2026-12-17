import streamlit as st
import joblib
import pandas as pd
from lime.lime_text import LimeTextExplainer


# =========================
# 페이지 설정
# =========================
st.set_page_config(
    page_title="Explainable Prompt Advisor",
    page_icon="🧠",
    layout="wide"
)


# =========================
# CSS 디자인
# =========================
st.markdown("""
<style>
.main {
    background-color: #f7f8fb;
}

.title-box {
    background: linear-gradient(135deg, #4f46e5, #06b6d4);
    padding: 35px;
    border-radius: 22px;
    color: white;
    margin-bottom: 25px;
}

.title-box h1 {
    font-size: 42px;
    margin-bottom: 10px;
}

.title-box p {
    font-size: 18px;
    opacity: 0.95;
}

.card {
    background-color: white;
    padding: 24px;
    border-radius: 18px;
    box-shadow: 0 4px 14px rgba(0,0,0,0.08);
    margin-bottom: 18px;
}

.small-label {
    font-size: 14px;
    color: #6b7280;
    margin-bottom: 4px;
}

.result-label {
    font-size: 30px;
    font-weight: 700;
    color: #111827;
}

.source-label {
    font-size: 14px;
    color: #4b5563;
    margin-top: 8px;
}

.prompt-box {
    background-color: #eef2ff;
    border-left: 6px solid #4f46e5;
    padding: 22px;
    border-radius: 14px;
    font-size: 17px;
    line-height: 1.7;
    white-space: pre-wrap;
}

.reason-box {
    background-color: #ecfeff;
    border-left: 6px solid #06b6d4;
    padding: 22px;
    border-radius: 14px;
    font-size: 16px;
    line-height: 1.7;
    white-space: pre-wrap;
}

.warning-box {
    background-color: #fff7ed;
    border-left: 6px solid #f97316;
    padding: 18px;
    border-radius: 14px;
    font-size: 15px;
    line-height: 1.6;
}

.info-box {
    background-color: #f0fdf4;
    border-left: 6px solid #22c55e;
    padding: 18px;
    border-radius: 14px;
    font-size: 15px;
    line-height: 1.6;
}
</style>
""", unsafe_allow_html=True)


# =========================
# 모델 불러오기
# =========================
@st.cache_resource
def load_models():
    purpose_model = joblib.load("purpose_model.pkl")
    topic_model = joblib.load("topic_model.pkl")
    return purpose_model, topic_model


purpose_model, topic_model = load_models()


# =========================
# 프롬프트 템플릿
# =========================
purpose_templates = {
    "발표": "고등학생 발표용으로, 청중이 이해하기 쉽게 발표 흐름에 맞게 설명해줘.",
    "시험": "시험 대비용으로, 핵심 개념과 자주 나오는 포인트, 헷갈리기 쉬운 부분을 중심으로 정리해줘.",
    "보고서": "보고서 형식으로, 탐구 동기, 이론적 배경, 핵심 내용, 결론이 드러나게 정리해줘.",
    "탐구": "탐구 활동으로 발전시킬 수 있게, 연구 질문, 가설, 변수, 탐구 방법, 예상 결과를 포함해 설명해줘.",
    "개념학습": "고등학생이 이해할 수 있도록 쉬운 표현과 예시를 사용해 설명해줘."
}

topic_templates = {
    "원리형": "왜 그런 현상이 일어나는지 원리를 중심으로 설명하고, 쉬운 비유와 예시를 포함해줘.",
    "과정형": "과정의 순서가 잘 드러나도록 단계별로 설명하고, 각 단계의 역할을 함께 정리해줘.",
    "사건형": "역사적 배경, 주요 전개, 결과, 사회적 영향을 시간 흐름에 따라 정리해줘.",
    "비교형": "공통점과 차이점을 기준으로 비교하고, 가능하면 표로 정리해줘.",
    "문제해결형": "문제의 원인, 해결 방안, 장단점, 실천 가능성을 중심으로 설명해줘.",
    "구조형": "구성 요소와 각 요소의 역할, 요소들 사이의 관계를 중심으로 설명해줘.",
    "토론형": "찬성 입장과 반대 입장의 근거를 균형 있게 정리하고, 핵심 쟁점을 설명해줘."
}


# =========================
# 규칙 기반 목적 분류
# =========================
def rule_based_purpose(question):
    q = str(question).lower().replace(" ", "")

    if any(k in q for k in ["발표", "발표자료", "발표대본", "ppt", "청중", "대본"]):
        return "발표"

    if any(k in q for k in ["시험", "시험대비", "빈출", "암기", "서술형", "기출"]):
        return "시험"

    if any(k in q for k in ["보고서", "서론", "본론", "결론", "탐구동기", "이론적배경"]):
        return "보고서"

    if any(k in q for k in ["탐구", "실험", "가설", "변수", "연구", "분석", "학술제"]):
        return "탐구"

    if any(k in q for k in ["쉽게", "알려줘", "설명해줘", "개념", "이해", "뭐야", "무엇"]):
        return "개념학습"

    return None


# =========================
# 규칙 기반 주제 특성 분류
# =========================
def rule_based_topic_type(question):
    q = str(question).lower().replace(" ", "")

    # 비교형
    if any(k in q for k in ["비교", "차이", "공통점", "장단점", "vs", "차이점", "뭐가달라"]):
        return "비교형"

    # 두 대상이 같이 제시된 경우 비교형으로 보정
    if any(k in q for k in ["와", "과", "랑", "하고", ","]):
        compare_objects = [
            "버즈", "아이폰", "갤럭시", "cpu", "gpu",
            "rnn", "transformer", "gpt", "챗봇",
            "태양광", "풍력", "전기차", "내연기관"
        ]
        if any(k in q for k in compare_objects):
            return "비교형"

    # 토론형
    if any(k in q for k in ["찬반", "토론", "쟁점", "입장", "찬성", "반대", "근거"]):
        return "토론형"

    # 문제해결형
    if any(k in q for k in ["해결", "방안", "방법", "개선", "대책", "문제점", "줄이", "피해"]):
        return "문제해결형"

    # 구조형
    if any(k in q for k in ["구조", "구성", "요소", "부품", "역할", "관계", "이루어져"]):
        return "구조형"

    # 사건형
    # 과정형보다 먼저 검사
    if any(k in q for k in [
        "혁명", "전쟁", "항쟁", "사건", "역사", "배경",
        "전개", "결과", "영향", "의의", "개혁", "운동",
        "조약", "독립", "민주화", "갑오개혁", "임진왜란"
    ]):
        return "사건형"

    # 원리형
    if any(k in q for k in ["원리", "왜", "이유", "작동", "작동방식", "원인"]):
        return "원리형"

    # 과정형
    # 가장 마지막에 검사
    if any(k in q for k in ["과정", "단계", "절차", "순서", "진행", "흐름"]):
        return "과정형"

    return None


# =========================
# 목적 유형 예측
# =========================
def predict_purpose(question, use_rule=True):
    rule_result = rule_based_purpose(question) if use_rule else None

    probs = purpose_model.predict_proba([question])[0]
    classes = purpose_model.classes_

    result = sorted(
        zip(classes, probs),
        key=lambda x: x[1],
        reverse=True
    )

    if rule_result is not None:
        return rule_result, result, "규칙 기반"

    pred = purpose_model.predict([question])[0]
    return pred, result, "머신러닝 모델"


# =========================
# 주제 특성 예측
# =========================
def predict_topic(question, use_rule=True):
    rule_result = rule_based_topic_type(question) if use_rule else None

    probs = topic_model.predict_proba([question])[0]
    classes = topic_model.classes_

    result = sorted(
        zip(classes, probs),
        key=lambda x: x[1],
        reverse=True
    )

    if rule_result is not None:
        return rule_result, result, "규칙 기반"

    pred = topic_model.predict([question])[0]
    return pred, result, "머신러닝 모델"


# =========================
# 통합형 프롬프트 생성
# =========================
def make_prompt(question, purpose, topic_type):
    return (
        f"{question}\n\n"
        f"{purpose_templates[purpose]} "
        f"{topic_templates[topic_type]}"
    )


# =========================
# 추천 이유 생성
# =========================
def make_reason(purpose, topic_type, purpose_source, topic_source):
    return f"""입력 질문은 목적 유형 중 '{purpose}'로 분류되었습니다.
목적 유형 판단 방식은 '{purpose_source}'입니다.

질문의 주제 특성은 '{topic_type}'으로 분류되었습니다.
주제 특성 판단 방식은 '{topic_source}'입니다.

따라서 목적에 맞는 조건과 주제 특성에 맞는 설명 방식을 함께 반영한 통합형 프롬프트를 추천했습니다.

'{purpose}' 목적에서는 사용자가 원하는 결과물의 활용 상황을 명확히 하는 것이 중요합니다.

'{topic_type}' 주제에서는 해당 유형에 맞는 설명 구조를 추가하는 것이 응답의 목적 달성도를 높이는 데 도움이 됩니다."""


# =========================
# 한국어 토큰 후처리
# =========================
def clean_korean_token(token):
    token = str(token).strip()

    particles = [
        "을", "를", "이", "가", "은", "는", "에", "에서",
        "으로", "로", "와", "과", "도", "만", "부터", "까지",
        "에게", "한테"
    ]

    for p in particles:
        if token.endswith(p) and len(token) > len(p) + 1:
            token = token[:-len(p)]
            break

    return token


# =========================
# LIME 설명 함수
# =========================
def explain_with_lime(model, question, target_label=None, top_n=5):
    class_names = list(model.classes_)

    pred_label = model.predict([question])[0]

    if target_label is None:
        target_label = pred_label

    if target_label not in class_names:
        return pred_label, pd.DataFrame(columns=["word", "contribution"])

    target_index = class_names.index(target_label)

    explainer = LimeTextExplainer(
        class_names=class_names,
        bow=True
    )

    exp = explainer.explain_instance(
        text_instance=question,
        classifier_fn=model.predict_proba,
        labels=[target_index],
        num_features=top_n
    )

    lime_list = exp.as_list(label=target_index)

    result_df = pd.DataFrame(
        lime_list,
        columns=["word", "contribution"]
    )

    # 긍정적으로 기여한 단어만 사용
    result_df = result_df[result_df["contribution"] > 0].copy()

    if len(result_df) == 0:
        return pred_label, result_df

    # 조사 제거
    result_df["word"] = result_df["word"].apply(clean_korean_token)

    # 중복 제거
    result_df = result_df.drop_duplicates(subset=["word"])

    # 너무 짧은 단어 제거
    result_df = result_df[result_df["word"].str.len() >= 2]

    # 기여도 높은 순 정렬
    result_df = result_df.sort_values(
        "contribution",
        ascending=False
    ).head(top_n)

    return pred_label, result_df


# =========================
# LIME 설명 문장 생성
# =========================
def make_lime_reason_sentence(
    purpose_pred,
    topic_pred,
    purpose_source,
    topic_source,
    purpose_reason,
    topic_reason
):
    # 목적 설명
    if purpose_source == "규칙 기반":
        purpose_text = (
            f"목적 유형은 명확한 키워드가 포함되어 있어 "
            f"규칙 기반 방식으로 '{purpose_pred}'으로 분류했습니다."
        )
    else:
        if len(purpose_reason) > 0:
            purpose_words = purpose_reason["word"].head(3).tolist()
            purpose_words_text = ", ".join([f'"{w}"' for w in purpose_words])

            purpose_text = (
                f"{purpose_words_text} 등의 단어가 "
                f"'{purpose_pred}' 유형 예측에 긍정적으로 작용했기 때문에 "
                f"목적 유형을 '{purpose_pred}'으로 분류했습니다."
            )
        else:
            purpose_text = (
                f"질문 전체의 표현 패턴을 바탕으로 "
                f"목적 유형을 '{purpose_pred}'으로 분류했습니다."
            )

    # 주제 특성 설명
    if topic_source == "규칙 기반":
        topic_text = (
            f"주제 특성 유형은 명확한 키워드가 포함되어 있어 "
            f"규칙 기반 방식으로 '{topic_pred}'으로 분류했습니다."
        )
    else:
        if len(topic_reason) > 0:
            topic_words = topic_reason["word"].head(3).tolist()
            topic_words_text = ", ".join([f'"{w}"' for w in topic_words])

            topic_text = (
                f"{topic_words_text} 등의 단어가 "
                f"'{topic_pred}' 유형 예측에 긍정적으로 작용했기 때문에 "
                f"주제 특성 유형을 '{topic_pred}'으로 분류했습니다."
            )
        else:
            topic_text = (
                f"질문 전체의 표현 패턴을 바탕으로 "
                f"주제 특성 유형을 '{topic_pred}'으로 분류했습니다."
            )

    return purpose_text + "\n\n" + topic_text


# =========================
# 화면 상단
# =========================
st.markdown("""
<div class="title-box">
    <h1>Explainable Prompt Advisor</h1>
    <p>사용자 질문의 목적과 주제 특성을 분석하고, LIME 기반 설명과 함께 더 효과적인 통합형 프롬프트를 추천합니다.</p>
</div>
""", unsafe_allow_html=True)


# =========================
# 입력 영역
# =========================
left, right = st.columns([1.15, 1])

with left:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("질문 입력")

    user_question = st.text_area(
        "AI에게 물어보고 싶은 질문을 입력하세요.",
        placeholder="예: 광합성 과정을 쉽게 설명해줘",
        height=150
    )

    analyze_button = st.button(
        "프롬프트 분석하기",
        use_container_width=True
    )

    st.markdown('</div>', unsafe_allow_html=True)

with right:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("분류 유형 안내")
    st.write("목적 유형")
    st.write("발표, 시험, 보고서, 탐구, 개념학습")
    st.write("")
    st.write("주제 특성 유형")
    st.write("원리형, 과정형, 사건형, 비교형, 문제해결형, 구조형, 토론형")
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown("""
    <div class="warning-box">
    이 시스템은 명확한 키워드가 포함된 질문은 규칙 기반으로 먼저 분류하고,
    명확한 단서가 부족한 질문은 머신러닝 모델로 분류합니다.
    또한 LIME 기법을 활용하여 어떤 단어가 머신러닝 분류 결과에 영향을 주었는지 설명합니다.
    </div>
    """, unsafe_allow_html=True)


# =========================
# 분석 실행
# =========================
if analyze_button:
    if not user_question.strip():
        st.warning("질문을 입력해 주세요.")

    else:
        # 1. 목적 유형 예측
        purpose_pred, purpose_probs, purpose_source = predict_purpose(user_question)

        # 2. 주제 특성 유형 예측
        topic_pred, topic_probs, topic_source = predict_topic(user_question)

        # 3. 통합형 프롬프트 생성
        recommended_prompt = make_prompt(
            user_question,
            purpose_pred,
            topic_pred
        )

        # 4. 일반 추천 이유 생성
        reason = make_reason(
            purpose_pred,
            topic_pred,
            purpose_source,
            topic_source
        )

        # 5. LIME 기반 설명 생성
        # 규칙 기반으로 분류되었더라도 참고용으로 LIME 결과는 계산 가능
        purpose_lime_pred, purpose_reason = explain_with_lime(
            purpose_model,
            user_question,
            target_label=purpose_pred,
            top_n=5
        )

        topic_lime_pred, topic_reason = explain_with_lime(
            topic_model,
            user_question,
            target_label=topic_pred,
            top_n=5
        )

        lime_sentence = make_lime_reason_sentence(
            purpose_pred,
            topic_pred,
            purpose_source,
            topic_source,
            purpose_reason,
            topic_reason
        )

        st.markdown("---")

        # =========================
        # 분류 결과 카드
        # =========================
        col1, col2 = st.columns(2)

        with col1:
            st.markdown('<div class="card">', unsafe_allow_html=True)
            st.markdown('<div class="small-label">예측 목적 유형</div>', unsafe_allow_html=True)
            st.markdown(f'<div class="result-label">{purpose_pred}</div>', unsafe_allow_html=True)
            st.markdown(f'<div class="source-label">판단 방식: {purpose_source}</div>', unsafe_allow_html=True)
            st.markdown('</div>', unsafe_allow_html=True)

        with col2:
            st.markdown('<div class="card">', unsafe_allow_html=True)
            st.markdown('<div class="small-label">예측 주제 특성 유형</div>', unsafe_allow_html=True)
            st.markdown(f'<div class="result-label">{topic_pred}</div>', unsafe_allow_html=True)
            st.markdown(f'<div class="source-label">판단 방식: {topic_source}</div>', unsafe_allow_html=True)
            st.markdown('</div>', unsafe_allow_html=True)

        # =========================
        # 예측 방식 요약
        # =========================
        st.subheader("분류 방식 요약")

        st.markdown(
            f"""
            <div class="info-box">
            목적 유형은 <b>{purpose_source}</b> 방식으로 판단되었고,
            주제 특성 유형은 <b>{topic_source}</b> 방식으로 판단되었습니다.
            </div>
            """,
            unsafe_allow_html=True
        )

        # =========================
        # 예측 확률 그래프
        # =========================
        st.subheader("목적 유형 예측 확률")

        purpose_df = pd.DataFrame(
            purpose_probs,
            columns=["목적 유형", "확률"]
        )
        purpose_df["확률"] = purpose_df["확률"] * 100

        st.bar_chart(
            purpose_df.set_index("목적 유형")
        )

        if purpose_source == "규칙 기반":
            st.caption("목적 유형은 규칙 기반으로 최종 결정되었으며, 위 그래프는 머신러닝 모델의 참고용 예측 확률입니다.")

        st.subheader("주제 특성 유형 예측 확률")

        topic_df = pd.DataFrame(
            topic_probs,
            columns=["주제 특성 유형", "확률"]
        )
        topic_df["확률"] = topic_df["확률"] * 100

        st.bar_chart(
            topic_df.set_index("주제 특성 유형")
        )

        if topic_source == "규칙 기반":
            st.caption("주제 특성 유형은 규칙 기반으로 최종 결정되었으며, 위 그래프는 머신러닝 모델의 참고용 예측 확률입니다.")

        # =========================
        # LIME 기반 분류 이유
        # =========================
        st.subheader("LIME 기반 분류 이유")

        st.markdown(
            f"""
            <div class="reason-box">
            {lime_sentence}
            </div>
            """,
            unsafe_allow_html=True
        )

        lime_col1, lime_col2 = st.columns(2)

        with lime_col1:
            st.write("목적 유형 분류에 기여한 단어")

            if purpose_source == "규칙 기반":
                st.info("목적 유형은 규칙 기반으로 최종 결정되었습니다. 아래 LIME 결과는 머신러닝 모델 기준 참고 설명입니다.")

            if len(purpose_reason) > 0:
                display_df = purpose_reason.copy()
                display_df.columns = ["단어", "기여도"]
                display_df["기여도"] = display_df["기여도"].round(4)

                st.dataframe(
                    display_df,
                    use_container_width=True
                )

                st.bar_chart(
                    display_df.set_index("단어")["기여도"]
                )

            else:
                st.info("뚜렷하게 긍정적으로 기여한 단어를 찾지 못했습니다.")

        with lime_col2:
            st.write("주제 특성 유형 분류에 기여한 단어")

            if topic_source == "규칙 기반":
                st.info("주제 특성 유형은 규칙 기반으로 최종 결정되었습니다. 아래 LIME 결과는 머신러닝 모델 기준 참고 설명입니다.")

            if len(topic_reason) > 0:
                display_df = topic_reason.copy()
                display_df.columns = ["단어", "기여도"]
                display_df["기여도"] = display_df["기여도"].round(4)

                st.dataframe(
                    display_df,
                    use_container_width=True
                )

                st.bar_chart(
                    display_df.set_index("단어")["기여도"]
                )

            else:
                st.info("뚜렷하게 긍정적으로 기여한 단어를 찾지 못했습니다.")

        # =========================
        # 추천 통합형 프롬프트
        # =========================
        st.subheader("추천 통합형 프롬프트")

        st.markdown(
            f'<div class="prompt-box">{recommended_prompt}</div>',
            unsafe_allow_html=True
        )

        st.text_area(
            "복사용 프롬프트",
            recommended_prompt,
            height=180
        )

        # =========================
        # 추천 이유
        # =========================
        st.subheader("추천 이유")

        st.markdown(
            f"""
            <div class="reason-box">
            {reason}
            </div>
            """,
            unsafe_allow_html=True
        )