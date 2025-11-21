"""
تطبيق لوحة القيادة الاقتصادية الشامل (World Bank AI Dashboard) - النسخة المصححة (Fix Data Fetching)
"""

import streamlit as st
import pandas as pd
import requests
import json
import re
import plotly.express as px
from io import BytesIO
from google import genai
from google.genai import types

# ========================================
# 1. إعدادات الصفحة والتصميم
# ========================================
st.set_page_config(
    page_title="لوحة القيادة الاقتصادية الذكية",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .main-header {font-size: 30px; font-weight: bold; color: #1E3A8A; text-align: center; margin-bottom: 20px;}
</style>
""", unsafe_allow_html=True)

# ========================================
# 2. تهيئة Gemini Client
# ========================================
@st.cache_resource
def get_gemini_client():
    api_key = st.secrets.get("GEMINI_API_KEY", None)
    if not api_key:
        st.sidebar.error("⚠️ مفتاح API مفقود! يرجى إضافته في secrets.toml")
        return None
    try:
        return genai.Client(api_key=api_key)
    except Exception as e:
        st.sidebar.error(f"❌ خطأ في الاتصال: {e}")
        return None

# ========================================
# 3. الذكاء الاصطناعي: تحليل الطلب (تم تحسين الدقة)
# ========================================
def parse_query(client, query):
    # تحسين التوجيه لضمان اختيار الأكواد الصحيحة للجزائر والدول العربية
    prompt = f"""
    أنت خبير بيانات اقتصادية. حلل الطلب التالي بدقة.
    الطلب: "{query}"
    
    المطلوب استخراجه في JSON:
    1. Country Codes (ISO-3): مثل DZA للجزائر, MAR للمغرب.
    2. Indicators: الأكواد الدقيقة.
    3. Years.

    إرشادات للأكواد (استخدم هذه الأكواد لضمان وجود بيانات):
    - الناتج المحلي (GDP): NY.GDP.MKTP.CD
    - الصادرات (Exports): NE.EXP.GNFS.CD  (استخدم القيمة بالدولار وليس النسبة المئوية إلا إذا طلب المستخدم ذلك)
    - الواردات (Imports): NE.IMP.GNFS.CD
    - التضخم (Inflation): FP.CPI.TOTL.ZG
    - البطالة (Unemployment): SL.UEM.TOTL.ZS
    
    أرجع JSON فقط:
    {{
        "countries": ["DZA"],
        "indicators": [
            {{"code": "NY.GDP.MKTP.CD", "name": "GDP"}},
            {{"code": "NE.EXP.GNFS.CD", "name": "Exports"}}
        ],
        "start": 2010,
        "end": 2023
    }}
    """
    try:
        response = client.models.generate_content(
            model='gemini-2.0-flash',
            contents=prompt,
            config=types.GenerateContentConfig(temperature=0.0)
        )
        if not response.text: return None
        clean_text = re.sub(r"```json|```", "", response.text).strip()
        return json.loads(clean_text)
    except Exception as e:
        st.error(f"❌ فشل تحليل الطلب: {e}")
        return None

# ========================================
# 4. جلب ومعالجة البيانات (تم إصلاح الخطأ هنا)
# ========================================
@st.cache_data(ttl=3600)
def fetch_and_process_data(countries, indicators, start, end):
    master_data = []
    # تنظيف أكواد الدول (إزالة المسافات)
    clean_countries = [c.strip() for c in countries]
    country_str = ";".join(clean_countries)

    progress_bar = st.progress(0)
    status_text = st.empty()

    for i, ind in enumerate(indicators):
        code = ind['code']
        name = ind['name']
        status_text.text(f"📥 جاري جلب: {name}...")
        progress_bar.progress((i + 1) / len(indicators))

        # رابط API
        url = f"https://api.worldbank.org/v2/country/{country_str}/indicator/{code}"
        params = {
            "date": f"{start}:{end}",
            "format": "json",
            "per_page": 5000
        }

        try:
            r = requests.get(url, params=params)

            if r.status_code != 200:
                continue # تخطي إذا كان الرابط خطأ

            data = r.json()

            # التحقق من وجود بيانات
            if isinstance(data, list) and len(data) > 1 and data[1]:
                for item in data[1]:
                    if item['value'] is not None:
                        # --- الإصلاح الجوهري هنا ---
                        # استخدام .get لتجنب الانهيار إذا لم يوجد كود الدولة
                        iso_code = item.get('countryiso3code', '')
                        if not iso_code:
                             # محاولة بديلة للحصول على الكود
                             iso_code = item.get('country', {}).get('id', '')

                        master_data.append({
                            "Country": item['country']['value'],
                            "CountryCode": iso_code,
                            "Year": int(item['date']),
                            "Indicator": name,
                            "Value": float(item['value'])
                        })
        except Exception as e:
            # طباعة الخطأ في الكونسول للمطور، والاستمرار
            print(f"Error fetching {name}: {e}")
            continue

    progress_bar.empty()
    status_text.empty()

    if not master_data:
        return pd.DataFrame()

    df_long = pd.DataFrame(master_data)

    # Pivot Table
    try:
        df_wide = df_long.pivot_table(
            index=['Country', 'CountryCode', 'Year'],
            columns='Indicator',
            values='Value'
        ).reset_index()
        return df_wide
    except Exception as e:
        st.error(f"خطأ في تنسيق الجدول: {e}")
        return df_long # إرجاع البيانات الخام في حال فشل التنسيق

# ========================================
# 5. الذكاء الاصطناعي: كتابة التقرير
# ========================================
def generate_full_report(client, df, countries):
    stats = df.describe().to_string()
    prompt = f"""
    بصفتك محلل بيانات اقتصادية، اكتب تقريراً باللغة العربية.
    الدول: {countries}
    الإحصائيات:
    {stats}
    
    حلل الاتجاهات، قارن بين المتغيرات (مثلاً هل زيادة الصادرات رفعت الناتج المحلي؟)، وقدم توقعات.
    """
    try:
        res = client.models.generate_content(
            model='gemini-2.0-flash',
            contents=prompt
        )
        return res.text
    except Exception:
        return "تعذر توليد التقرير."

# ========================================
# 6. الواجهة الرئيسية
# ========================================
def main():
    st.markdown('<div class="main-header">🌍 لوحة تحليل بيانات البنك الدولي</div>', unsafe_allow_html=True)

    client = get_gemini_client()

    # Session State
    if 'generated_report' not in st.session_state:
        st.session_state['generated_report'] = None
    if 'data_fetched' not in st.session_state:
        st.session_state['data_fetched'] = False

    # Sidebar
    with st.sidebar:
        st.header("🔍 بحث البيانات")
        default_query = "أعطني الواردات والصادرات والناتج المحلي للجزائر من 2010 إلى 2022"
        query = st.text_area("طلبك:", value=default_query, height=100)
        run_btn = st.button("🚀 تحليل وجلب البيانات", type="primary")

    # Logic
    if run_btn and query:
        if not client:
            st.error("API Key Missing.")
            st.stop()

        st.session_state['generated_report'] = None

        with st.spinner("🤖 جاري تحليل الطلب..."):
            parsed = parse_query(client, query)

        if not parsed:
            st.error("❌ لم يتم فهم الطلب.")
            st.stop()

        with st.expander("✅ تفاصيل البحث (الأكواد المستخرجة)"):
            st.json(parsed)

        # جلب البيانات
        df = fetch_and_process_data(
            parsed.get('countries', []),
            parsed.get('indicators', []),
            parsed.get('start', 2000),
            parsed.get('end', 2023)
        )

        if df.empty:
            st.error("❌ لا توجد بيانات. (قد يكون الكود غير مدعوم لهذه الدولة، أو لا توجد بيانات لهذه السنوات)")
            st.stop()

        st.session_state['df'] = df
        st.session_state['parsed'] = parsed
        st.session_state['data_fetched'] = True

    # Display
    if st.session_state['data_fetched'] and 'df' in st.session_state:
        df = st.session_state['df']
        parsed = st.session_state['parsed']

        # KPIs
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("السجلات", len(df))
        col2.metric("الدول", len(df['Country'].unique()))
        col3.metric("المؤشرات", len(df.columns) - 3)
        col4.metric("الفترة", f"{df['Year'].min()} - {df['Year'].max()}")

        st.markdown("---")

        tabs = st.tabs(["📈 الرسوم والخرائط", "🔢 البيانات", "🔥 الارتباط", "📝 التقرير", "💾 تصدير"])

        indicators_cols = [c for c in df.columns if c not in ['Country', 'CountryCode', 'Year']]

        # Tab 1: Charts
        with tabs[0]:
            # Map (Optional)
            if len(df['Country'].unique()) > 0 and indicators_cols:
                try:
                    sel_map = st.selectbox("خريطة لمؤشر:", indicators_cols, key="map_sel")
                    fig_map = px.choropleth(
                        df, locations="CountryCode", color=sel_map,
                        hover_name="Country", animation_frame="Year",
                        title=f"خريطة: {sel_map}"
                    )
                    st.plotly_chart(fig_map, use_container_width=True)
                except Exception:
                    st.warning("لا يمكن رسم الخريطة (نقص في أكواد الدول).")

            st.divider()

            # Line Charts
            for col in indicators_cols:
                fig = px.line(df, x='Year', y=col, color='Country', markers=True, title=col)
                st.plotly_chart(fig, use_container_width=True)

        # Tab 2: Data
        with tabs[1]:
            st.dataframe(df, use_container_width=True)
            st.write("ملخص إحصائي:")
            st.dataframe(df.describe(), use_container_width=True)

        # Tab 3: Correlation & Trend
        with tabs[2]:
            c1, c2 = st.columns(2)
            with c1:
                if len(indicators_cols) > 1:
                    corr = df[indicators_cols].corr()
                    fig_c = px.imshow(corr, text_auto=".2f", title="مصفوفة الارتباط")
                    st.plotly_chart(fig_c, use_container_width=True)
                else:
                    st.info("مصفوفة الارتباط تحتاج أكثر من مؤشر.")

            with c2:
                if indicators_cols:
                    # Trendline
                    tgt = st.selectbox("تحليل الاتجاه لـ:", indicators_cols, key="trend_sel")
                    fig_t = px.scatter(df, x="Year", y=tgt, color="Country", trendline="ols", title=f"اتجاه {tgt}")
                    st.plotly_chart(fig_t, use_container_width=True)

        # Tab 4: Report
        with tabs[3]:
            if st.button("✨ توليد التقرير"):
                with st.spinner("يكتب التقرير..."):
                    rep = generate_full_report(client, df, parsed['countries'])
                    st.session_state['generated_report'] = rep

            if st.session_state['generated_report']:
                st.markdown(st.session_state['generated_report'])
                st.download_button("تحميل التقرير", st.session_state['generated_report'], "report.txt")

        # Tab 5: Export
        with tabs[4]:
            buf = BytesIO()
            with pd.ExcelWriter(buf) as w: df.to_excel(w, index=False)
            st.download_button("تحميل Excel", buf.getvalue(), "data.xlsx")

if __name__ == "__main__":
    main()