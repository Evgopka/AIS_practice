import streamlit as st
from ultralytics import YOLO
import cv2
import numpy as np
from PIL import Image
import json
from datetime import datetime, timedelta
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import os
import io
from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Paragraph, Spacer, Image as RLImage
from reportlab.lib.units import inch
import matplotlib.pyplot as plt

st.set_page_config(page_title="Учет жирафов", layout="wide")
st.title("🦒 Учет жирафов в зоопарке")

# Инициализация файла истории, если его нет
HISTORY_FILE = "detection_history.json"
if not os.path.exists(HISTORY_FILE):
    with open(HISTORY_FILE, "w") as f:
        json.dump([], f)

# Загружаем модель (кешируем)
@st.cache_resource
def load_model():
    return YOLO('yolov8n.pt')

model = load_model()

# Функции для работы с историей
def load_history():
    """Загружает историю из JSON файла"""
    try:
        with open(HISTORY_FILE, "r") as f:
            history = json.load(f)
        return history
    except:
        return []

def save_to_history(log_entry):
    """Сохраняет новую запись в историю"""
    history = load_history()
    history.append(log_entry)
    with open(HISTORY_FILE, "w") as f:
        json.dump(history, f, indent=2)
    return history

def get_statistics(history):
    """Рассчитывает статистику на основе истории"""
    if not history:
        return {}
    
    df = pd.DataFrame(history)
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    df['date'] = df['timestamp'].dt.date
    df['hour'] = df['timestamp'].dt.hour
    df['day_of_week'] = df['timestamp'].dt.day_name()
    
    stats = {
        'total_detections': len(df),
        'total_giraffes': df['giraffe_count'].sum(),
        'avg_giraffes_per_image': df['giraffe_count'].mean(),
        'max_giraffes_in_one_image': df['giraffe_count'].max(),
        'most_common_count': df['giraffe_count'].mode().iloc[0] if not df['giraffe_count'].mode().empty else 0,
        'detections_today': len(df[df['date'] == datetime.now().date()]),
        'giraffes_today': df[df['date'] == datetime.now().date()]['giraffe_count'].sum() if len(df[df['date'] == datetime.now().date()]) > 0 else 0,
        'avg_confidence': df['avg_confidence'].mean() if 'avg_confidence' in df.columns else 0
    }
    
    # Статистика за последние 7 дней
    last_7_days = df[df['timestamp'] >= datetime.now() - timedelta(days=7)]
    if not last_7_days.empty:
        stats['last_7_days_detections'] = len(last_7_days)
        stats['last_7_days_giraffes'] = last_7_days['giraffe_count'].sum()
        stats['trend_7_days'] = "📈 Растет" if len(last_7_days) > len(df)/len(df['date'].unique())*7 else "📉 Снижается"
    else:
        stats['trend_7_days'] = "➡️ Стабильно"
    
    return stats, df

# Функции для генерации отчетов
def generate_excel_report(df, stats):
    """Генерация Excel отчета"""
    output = io.BytesIO()
    
    with pd.ExcelWriter(output, engine='openpyxl') as writer:
        # Лист 1: Общая статистика
        stats_df = pd.DataFrame([stats]).T.reset_index()
        stats_df.columns = ['Показатель', 'Значение']
        stats_df.to_excel(writer, sheet_name='Общая статистика', index=False)
        
        # Лист 2: Детальная история
        detailed_df = df.copy()
        detailed_df['timestamp'] = detailed_df['timestamp'].dt.strftime('%Y-%m-%d %H:%M:%S')
        detailed_df.to_excel(writer, sheet_name='Детальная история', index=False)
        
        # Лист 3: Ежедневная статистика
        daily_stats = df.groupby('date').agg({
            'giraffe_count': ['sum', 'mean', 'max', 'count'],
            'avg_confidence': 'mean'
        }).round(2)
        daily_stats.columns = ['Всего жирафов', 'Среднее на фото', 'Максимум', 'Количество фото', 'Средняя уверенность']
        daily_stats.to_excel(writer, sheet_name='Ежедневная статистика')
        
        # Лист 4: Почасовой анализ
        hourly_stats = df.groupby('hour').agg({
            'giraffe_count': 'sum',
            'filename': 'count'
        }).rename(columns={'giraffe_count': 'Всего жирафов', 'filename': 'Количество фото'})
        hourly_stats.to_excel(writer, sheet_name='Почасовой анализ')
    
    output.seek(0)
    return output

def generate_comprehensive_report(df, stats):
    """Генерация комплексного отчета с графиками"""
    # Создаем временный файл для изображений
    temp_dir = "temp_reports"
    os.makedirs(temp_dir, exist_ok=True)
    
    # Создаем графики
    fig1, ax1 = plt.subplots(figsize=(10, 6))
    daily_stats = df.groupby('date')['giraffe_count'].sum()
    ax1.plot(daily_stats.index, daily_stats.values, marker='o', color='#2E8B57', linewidth=2)
    ax1.set_title('Динамика обнаружения жирафов по дням', fontsize=14, fontweight='bold')
    ax1.set_xlabel('Дата')
    ax1.set_ylabel('Количество жирафов')
    ax1.grid(True, alpha=0.3)
    ax1.tick_params(axis='x', rotation=45)
    plt.tight_layout()
    chart_path1 = os.path.join(temp_dir, "daily_chart.png")
    plt.savefig(chart_path1, dpi=150, bbox_inches='tight')
    plt.close()
    
    # Гистограмма распределения
    fig2, ax2 = plt.subplots(figsize=(10, 6))
    count_distribution = df['giraffe_count'].value_counts().sort_index()
    ax2.bar(count_distribution.index.astype(str), count_distribution.values, color='#4682B4')
    ax2.set_title('Распределение по количеству жирафов на фото', fontsize=14, fontweight='bold')
    ax2.set_xlabel('Количество жирафов')
    ax2.set_ylabel('Частота')
    plt.tight_layout()
    chart_path2 = os.path.join(temp_dir, "distribution_chart.png")
    plt.savefig(chart_path2, dpi=150, bbox_inches='tight')
    plt.close()
    
    return chart_path1, chart_path2

# Сайдбар с навигацией
st.sidebar.title("Навигация")
page = st.sidebar.radio(
    "Выберите страницу:",
    ["🦒 Детекция жирафов", "📊 Статистика", "📈 Графики", "🕰️ История", "📄 Отчеты"]
)

# Главная страница - детекция
if page == "🦒 Детекция жирафов":
    # Загрузка изображения
    uploaded_file = st.file_uploader(
        "Загрузите фото с жирафами", 
        type=['jpg', 'jpeg', 'png']
    )

    if uploaded_file is not None:
        # Получаем имя файла без расширения
        filename = uploaded_file.name
        filename_without_ext = os.path.splitext(filename)[0]
        
        # Конвертируем в OpenCV формат
        image = Image.open(uploaded_file)
        image_np = np.array(image)
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Исходное изображение")
            st.image(image)
        
        # Детекция
        with st.spinner("Ищем жирафов..."):
            results = model(image_np, conf=0.5)
            
            # Обрабатываем результаты
            result_image = image_np.copy()
            giraffe_count = 0
            confidences = []
            
            for r in results:
                boxes = r.boxes
                if boxes is not None:
                    for box in boxes:
                        if int(box.cls[0]) == 23:  # Класс "жираф"
                            giraffe_count += 1
                            confidence = float(box.conf[0])
                            confidences.append(confidence)
                            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                            cv2.rectangle(result_image, (x1, y1), (x2, y2), (0, 255, 0), 3)
                            cv2.putText(result_image, f"giraffe {confidence:.2f}", (x1, y1-10),
                                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        with col2:
            st.subheader(f"Результат: найдено {giraffe_count} жирафов")
            st.image(result_image)
            
            # Информация о детекции
            if giraffe_count > 0:
                st.info(f"**Средняя уверенность модели:** {np.mean(confidences):.2%}")
        
        # Сохраняем результат в историю
        log_entry = {
            "timestamp": datetime.now().isoformat(),
            "filename": filename,
            "giraffe_count": giraffe_count,
            "image_size": f"{image_np.shape[1]}x{image_np.shape[0]}",
            "avg_confidence": float(np.mean(confidences)) if confidences else 0,
            "detection_id": len(load_history()) + 1
        }
        
        save_to_history(log_entry)
        
        # Статистика
        st.success(f"✅ Обнаружено жирафов: {giraffe_count}")
        
        col3, col4 = st.columns(2)
        with col3:
            st.download_button(
                label="📥 Скачать изображение с детекцией",
                data=cv2.imencode('.jpg', result_image)[1].tobytes(),
                file_name=f"detected_{filename}",
                mime="image/jpeg"
            )
        with col4:
            st.download_button(
                label="📄 Скачать JSON данных",
                data=json.dumps(log_entry, indent=2),
                file_name=f"detection_data_{filename_without_ext}.json",
                mime="application/json"
            )

# Страница статистики
elif page == "📊 Статистика":
    st.header("📊 Статистика обнаружения жирафов")
    
    history = load_history()
    
    if not history:
        st.info("История пока пуста. Загрузите изображения на странице детекции.")
    else:
        stats, df = get_statistics(history)
        
        # Ключевые метрики
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Всего обнаружений", stats['total_detections'])
        with col2:
            st.metric("Всего жирафов", stats['total_giraffes'])
        with col3:
            st.metric("Среднее на фото", f"{stats['avg_giraffes_per_image']:.1f}")
        with col4:
            st.metric("Максимум в одном фото", stats['max_giraffes_in_one_image'])
        
        col5, col6, col7 = st.columns(3)
        with col5:
            st.metric("Обнаружений сегодня", stats['detections_today'])
        with col6:
            st.metric("жирафов сегодня", stats['giraffes_today'])
        with col7:
            st.metric("Тренд (7 дней)", stats['trend_7_days'])
        
        # Распределение по количеству жирафов
        st.subheader("📈 Распределение по количеству жирафов на фото")
        count_distribution = df['giraffe_count'].value_counts().sort_index()
        
        fig1 = px.bar(
            x=count_distribution.index.astype(str),
            y=count_distribution.values,
            labels={'x': 'Количество жирафов', 'y': 'Частота'},
            title="Сколько жирафов чаще всего находят на одном фото"
        )
        fig1.update_traces(marker_color='#2E8B57')
        st.plotly_chart(fig1, use_container_width=True)

# Страница графиков
elif page == "📈 Графики":
    st.header("📈 Визуализация истории обнаружений")
    
    history = load_history()
    
    if not history:
        st.info("История пока пуста. Загрузите изображения на странице детекции.")
    else:
        _, df = get_statistics(history)
        
        # График 1: Динамика обнаружений по дням
        st.subheader("📅 Динамика обнаружений по дням")
        
        daily_stats = df.groupby('date').agg({
            'giraffe_count': 'sum',
            'filename': 'count'
        }).rename(columns={'giraffe_count': 'Всего жирафов', 'filename': 'Количество фото'})
        
        fig1 = make_subplots(specs=[[{"secondary_y": True}]])
        
        fig1.add_trace(
            go.Scatter(
                x=daily_stats.index, 
                y=daily_stats['Всего жирафов'],
                name="Всего жирафов",
                line=dict(color='#2E8B57', width=3),
                mode='lines+markers'
            ),
            secondary_y=False
        )
        
        fig1.add_trace(
            go.Bar(
                x=daily_stats.index,
                y=daily_stats['Количество фото'],
                name="Количество фото",
                marker_color='#87CEEB',
                opacity=0.6
            ),
            secondary_y=True
        )
        
        fig1.update_layout(
            title="Динамика обнаружений жирафов по дням",
            xaxis_title="Дата",
            hovermode="x unified"
        )
        fig1.update_yaxes(title_text="Количество жирафов", secondary_y=False)
        fig1.update_yaxes(title_text="Количество фото", secondary_y=True)
        
        st.plotly_chart(fig1, use_container_width=True)
        
        # График 2: Распределение по времени суток
        st.subheader("🕒 Распределение обнаружений по времени суток")
        
        hour_distribution = df['hour'].value_counts().sort_index()
        
        fig2 = px.bar(
            x=hour_distribution.index,
            y=hour_distribution.values,
            labels={'x': 'Час дня', 'y': 'Количество обнаружений'},
            title="В какое время чаще всего обнаруживают жирафов"
        )
        fig2.update_traces(marker_color='#FFA500')
        fig2.update_xaxes(tickmode='linear', dtick=1)
        st.plotly_chart(fig2, use_container_width=True)
        
        # График 4: Кумулятивная сумма жирафов
        st.subheader("📊 Кумулятивное количество обнаруженных жирафов")
        
        df_sorted = df.sort_values('timestamp')
        df_sorted['cumulative_giraffes'] = df_sorted['giraffe_count'].cumsum()
        df_sorted['cumulative_detections'] = range(1, len(df_sorted) + 1)
        
        fig4 = make_subplots(specs=[[{"secondary_y": True}]])
        
        fig4.add_trace(
            go.Scatter(
                x=df_sorted['timestamp'],
                y=df_sorted['cumulative_giraffes'],
                name="Кумулятивное количество жирафов",
                line=dict(color='#8B4513', width=3),
                fill='tozeroy',
                fillcolor='rgba(139, 69, 19, 0.2)'
            ),
            secondary_y=False
        )
        
        fig4.add_trace(
            go.Scatter(
                x=df_sorted['timestamp'],
                y=df_sorted['cumulative_detections'],
                name="Кумулятивное количество фото",
                line=dict(color='#4682B4', width=2, dash='dash')
            ),
            secondary_y=True
        )
        
        fig4.update_layout(
            title="Прогресс обнаружений жирафов",
            xaxis_title="Дата и время",
            hovermode="x unified"
        )
        fig4.update_yaxes(title_text="Количество жирафов", secondary_y=False)
        fig4.update_yaxes(title_text="Количество фото", secondary_y=True)
        
        st.plotly_chart(fig4, use_container_width=True)
        
        # Кнопка экспорта данных
        st.download_button(
            label="📥 Экспортировать данные для анализа",
            data=df.to_csv(index=False).encode('utf-8'),
            file_name="giraffe_detection_history.csv",
            mime="text/csv"
        )

# Страница истории
elif page == "🕰️ История":
    st.header("📋 История всех обнаружений")
    
    history = load_history()
    
    if not history:
        st.info("История пока пуста. Загрузите изображения на странице детекции.")
    else:
        # Фильтры
        col1, col2 = st.columns(2)
        with col1:
            min_giraffes = st.slider("Минимальное количество жирафов", 0, 50, 0)
        with col2:
            sort_by = st.selectbox("Сортировать по", 
                                 ["Дате (новые)", "Дате (старые)", "Количеству жирафов (убыв.)", "Количеству жирафов (возр.)"])
        
        # Применяем фильтры
        df = pd.DataFrame(history)
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        df = df[df['giraffe_count'] >= min_giraffes]
        
        if sort_by == "Дате (новые)":
            df = df.sort_values('timestamp', ascending=False)
        elif sort_by == "Дате (старые)":
            df = df.sort_values('timestamp', ascending=True)
        elif sort_by == "Количеству жирафов (убыв.)":
            df = df.sort_values('giraffe_count', ascending=False)
        else:
            df = df.sort_values('giraffe_count', ascending=True)
        
        # Форматируем для отображения
        display_df = df.copy()
        display_df['timestamp'] = display_df['timestamp'].dt.strftime('%Y-%m-%d %H:%M:%S')
        
        # Показываем таблицу
        st.dataframe(
            display_df[['timestamp', 'filename', 'giraffe_count', 'image_size']],
            use_container_width=True,
            column_config={
                "timestamp": "Дата и время",
                "filename": "Имя файла",
                "giraffe_count": "Количество жирафов",
                "image_size": "Размер изображения"
            }
        )
        
        # Кнопка очистки истории
        if st.button("🧹 Очистить историю", type="secondary"):
            with open(HISTORY_FILE, "w") as f:
                json.dump([], f)
            st.success("История очищена!")
            st.rerun()

# Новая страница: Отчеты
elif page == "📄 Отчеты":
    st.header("📄 Генерация отчетов")
    
    history = load_history()
    
    if not history:
        st.info("История пока пуста. Загрузите изображения на странице детекции.")
    else:
        stats, df = get_statistics(history)
        
        st.info("""
        **Доступные форматы отчетов:**
        - **Excel**: Полная детализация с несколькими листами для глубокого анализа
        """)
        
        # Параметры отчета
        col1, _ = st.columns(2)
        with col1:
            report_type = st.selectbox(
                "Тип отчета",
                ["Ежедневный отчет", "Недельный отчет", "Полный отчет за весь период"]
            )
        
        # Период отчета
        if report_type == "Ежедневный отчет":
            report_date = st.date_input("Выберите дату", datetime.now())
            filtered_df = df[df['date'] == report_date]
            if filtered_df.empty:
                st.warning(f"Нет данных за {report_date}")
                filtered_df = pd.DataFrame()
        elif report_type == "Недельный отчет":
            week_ago = datetime.now() - timedelta(days=7)
            filtered_df = df[df['timestamp'] >= week_ago]
        else:
            filtered_df = df
        
        if not filtered_df.empty:
            # Показываем предварительный просмотр
            st.subheader("📊 Предварительный просмотр отчета")
            
            col_preview1, col_preview2, col_preview3 = st.columns(3)
            with col_preview1:
                st.metric("Количество записей", len(filtered_df))
            with col_preview2:
                st.metric("Всего жирафов", filtered_df['giraffe_count'].sum())
            with col_preview3:
                st.metric("Период", f"{filtered_df['date'].min()} - {filtered_df['date'].max()}")
            
            # Генерация отчетов
            st.subheader("🚀 Генерация отчетов")
            
            col_report1, _ = st.columns(2)
            
            with col_report1:
                st.markdown("### 📊 Excel отчет")
                st.markdown("""
                **Включает:**
                - Общая статистика
                - Детальная история
                - Ежедневная статистика
                - Почасовой анализ
                """)
                
                # Генерация Excel
                excel_buffer = generate_excel_report(filtered_df, stats)
                
                st.download_button(
                    label="⬇️ Скачать Excel отчет",
                    data=excel_buffer,
                    file_name=f"giraffe_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    help="Нажмите для скачивания отчета в формате Excel"
                )
            
            # Пример содержимого отчета
            with st.expander("📋 Предпросмотр содержимого отчета"):
                st.write("**Общая статистика:**")
                preview_stats = {
                    "Период": f"{filtered_df['date'].min()} - {filtered_df['date'].max()}",
                    "Количество записей": len(filtered_df),
                    "Всего жирафов": int(filtered_df['giraffe_count'].sum()),
                    "Среднее на фото": f"{filtered_df['giraffe_count'].mean():.1f}",
                    "Максимум в фото": int(filtered_df['giraffe_count'].max())
                }
                st.json(preview_stats)
                
                if len(filtered_df) > 0:
                    st.write("**Последние 5 записей:**")
                    st.dataframe(filtered_df[['timestamp', 'filename', 'giraffe_count']].head())
        else:
            st.warning("Нет данных для выбранного периода. Выберите другой период или загрузите больше данных.")

# Информация в сайдбаре
st.sidebar.markdown("---")
st.sidebar.info(
    """
    **📊 Статистика обновляется автоматически**
    
    Каждое обнаружение сохраняется в историю
    и используется для построения графиков.
    
    Используемая модель: YOLOv8n
    Класс жирафа: 23
    """
)

# Показываем краткую статистику в сайдбаре
history = load_history()
if history:
    stats, _ = get_statistics(history)
    st.sidebar.markdown("---")
    st.sidebar.subheader("Быстрая статистика")
    st.sidebar.write(f"📸 Всего фото: {stats['total_detections']}")
    st.sidebar.write(f"🦒 Всего жирафов: {stats['total_giraffes']}")
    st.sidebar.write(f"📅 Сегодня: {stats['giraffes_today']} жирафов")