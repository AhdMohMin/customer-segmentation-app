import streamlit as st
import tensorflow as tf
import numpy as np
import joblib
#------------------------------------load----------------
model=tf.keras.models.load_model("customer_segmentation_model.keras")
scaler=joblib.load("scaler.pkl")
#-------------------------------------------UI Headers--------------
st.title("🎯 نظام تصنيف شرائح العملاء")
st.write("أدخل بيانات العميل لمعرفة الشريحة التسويقية المناسبة له فوراً.")
st.divider()

#--------------------------------------user inputs----------------------
age=st.number_input("عمر العميل (بالسنوات)",min_value=18,max_value=80,value=35)
income = st.number_input("الدخل السنوي للعميل (بالدولار):", min_value=10000, max_value=150000, value=50000, step=1000)
spending_score = st.slider("معدل الإنفاق (من 1 إلى 100):", min_value=1, max_value=100, value=50)
visits_per_month = st.slider("عدد الزيارات الشهرية للفرع/الموقع:", min_value=1, max_value=30, value=5)
st.divider()

#--------------------------------------------
if st.button("🚀 تصنيف العميل الآن", type="primary"):
    raw_data = np.array([[age, income, spending_score, visits_per_month]])
    scaled_data = scaler.transform(raw_data)
    prediction = model.predict(scaled_data)
    predicted_class = np.argmax(prediction[0])
    segment_info = {
        0: {"name": "Basic (عميل عادي)", "color": "blue", "desc": "حجم إنفاق منخفض وزيارات قليلة. يحتاج عروض تشجيعية."},
        1: {"name": "Silver (عميل فضي)", "color": "gray", "desc": "عميل متوسط الإنفاق. يمكن ترقيته بشحنات مجانية."},
        2: {"name": "Gold (عميل ذهبي)", "color": "orange", "desc": "عميل ممتاز عالي الإنفاق وزياراته منتظمة."},
        3: {"name": "VIP (عميل ماسي)", "color": "green", "desc": "من أهم العملاء! يتطلب خدمة عملاء خاصة وهدايا حصرية."}
    }
    result = segment_info[predicted_class]
    st.success(f"🎯 الشريحة المتوقعة: **{result['name']}**")
    st.info(f"💡 التوصية التسويقية: {result['desc']}")