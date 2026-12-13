import streamlit as st
from main import predict

st.set_page_config(page_title="LABR Book Review Sentiment",layout="centered")

# Light RTL helper for Arabic text display
st.markdown(
    """
    <style>
    .rtl-box {
        direction: rtl;
        text-align: right;
        font-size: 1.05rem;
        line-height: 1.6;
    }
    textarea {
        direction: rtl !important;
        text-align: right !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("Arabic Book Review Sentiment")
st.caption("Predict **Negative**, **Neutral**, or **Positive** sentiment on Arabic book reviews.")

# Arabic book review sample buttons
col1, col2, col3 = st.columns(3)
if col1.button("مراجعة سلبية", use_container_width=True):
    st.session_state["review_input"] = "الكتاب ممل جداً والأسلوب ضعيف ولم أستطع إكماله."
if col2.button("مراجعة محايدة", use_container_width=True):
    st.session_state["review_input"] = "الكتاب متوسط، بعض الفصول جيدة وأخرى عادية جداً."
if col3.button("مراجعة إيجابية", use_container_width=True):
    st.session_state["review_input"] = "رواية رائعة وممتعة للغاية، أنصح بقراءتها بشدة!"

review_text = st.text_area(
    "اكتب أو الصق مراجعة كتاب (Arabic Book Review):",
    key="review_input",
    height=130,
    placeholder="اكتب مراجعة الكتاب هنا...",
)

# -analyze action
if st.button("Analyze Review", type="primary", use_container_width=True):
    if not review_text.strip():
        st.warning("Please enter a book review before analyzing.")
    else:
        with st.spinner("Analyzing book review..."):
            try:
                result = predict(review_text)
                label = result["label"]
                probs = result["probabilities"]
                confidence = probs[label]

                st.divider()

                if label == "Positive":
                    st.success(f"**Prediction:** {label} ({confidence * 100:.1f}% confidence)")
                elif label == "Negative":
                    st.error(f"**Prediction:** {label} ({confidence * 100:.1f}% confidence)")
                else:
                    st.info(f"**Prediction:** {label} ({confidence * 100:.1f}% confidence)")

                st.subheader("Class Probabilities")
                for cls_name, prob in probs.items():
                    st.write(f"**{cls_name}:** {prob * 100:.2f}%")
                    st.progress(prob)

                with st.expander("View Preprocessed Tokens"):
                    st.markdown(
                        f"<div class='rtl-box'>{' • '.join(result['tokens']) if result['tokens'] else 'No tokens'}</div>",
                        unsafe_allow_html=True,
                    )

            except Exception as e:
                st.error(f"Prediction failed: {e}")
