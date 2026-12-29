"""Educational PPE detection dashboard. Place trusted best_ppe_yolo.pt beside this file."""
import io
import time
from pathlib import Path
from xml.sax.saxutils import escape

import pandas as pd
import streamlit as st
from PIL import Image, ImageOps
from ultralytics import YOLO
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image as PDFImage
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4

st.set_page_config(page_title='AI PPE Detection', page_icon='🦺', layout='wide')
MODEL_PATH = Path(__file__).resolve().parent / 'best_ppe_yolo.pt'

# 1. Load the trained detector once per session.
def load_model():
    if 'ppe_model' not in st.session_state:
        st.session_state.ppe_model = YOLO(str(MODEL_PATH))
    return st.session_state.ppe_model

# 2. Generate a downloadable PDF report in memory.
def make_pdf(original, annotated, table, filename, conf, iou, elapsed):
    buffer = io.BytesIO()
    styles = getSampleStyleSheet()
    story = [Paragraph('PPE Object Detection Report', styles['Title']),
             Paragraph('Ir. Dr. Marni Azira Markom | Faculty of Intelligent Computing | UniMAP', styles['Normal']),
             Spacer(1, 12), Paragraph('Image: ' + escape(filename), styles['Normal']),
             Paragraph(f'Confidence threshold: {conf:.2f} | NMS IoU: {iou:.2f}', styles['Normal']),
             Paragraph(f'Detections: {len(table)} | Prediction call: {elapsed:.1f} ms', styles['Normal'])]
    for title, image in [('Original image', original), ('Annotated image', annotated)]:
        stream = io.BytesIO()
        image.save(stream, format='PNG')
        stream.seek(0)
        w, h = image.size
        scale = min(470/w, 220/h)
        story.extend([Spacer(1, 10), Paragraph(title, styles['Heading2']), PDFImage(stream, width=w*scale, height=h*scale)])
    rows = [['ID', 'Class', 'Confidence']]
    for _, row in table.iterrows():
        rows.append([str(row['Object ID']), Paragraph(escape(str(row['Class'])), styles['Normal']), f"{row['Confidence (%)']:.2f}%"])
    if table.empty:
        rows.append(['-', 'No detections', '-'])
    t = Table(rows, colWidths=[50, 300, 100], repeatRows=1)
    t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#14634e')),('TEXTCOLOR',(0,0),(-1,0),colors.white),('GRID',(0,0),(-1,-1),0.4,colors.lightgrey),('VALIGN',(0,0),(-1,-1),'TOP')]))
    story.extend([Spacer(1,12), t, Spacer(1,12), Paragraph('Educational demonstration only. Detections are not a reliable assessment of worker PPE compliance. Missing detections do not establish absence of PPE.', styles['Normal'])])
    SimpleDocTemplate(buffer, pagesize=A4).build(story)
    return buffer.getvalue()

# 3. Dashboard header and controls.
st.markdown('''<div style="background:#14634e;color:white;padding:24px;border-radius:12px"><h1 style="color:white;margin:0">AI Construction Site PPE Detection</h1><p>Object Detection Using YOLO | IMJ41203 Artificial Intelligence</p><p>Ir. Dr. Marni Azira Markom | Faculty of Intelligent Computing | UniMAP</p></div>''', unsafe_allow_html=True)
st.warning('Educational demonstration only. Do not use this model as a construction safety compliance system.')
with st.sidebar:
    st.header('Detection settings')
    conf = st.slider('Confidence threshold', 0.05, 0.95, 0.25, 0.05)
    iou = st.slider('NMS IoU threshold', 0.10, 0.90, 0.45, 0.05)
    imgsz = st.selectbox('Inference image size', [320,416,640], index=0)
    st.caption('Lower confidence may retain more false positives. NMS IoU controls suppression of overlapping predictions.')
if not MODEL_PATH.is_file():
    st.error('Missing best_ppe_yolo.pt. Download it from Cell 13 and place it beside app.py.')
    st.stop()
try:
    model = load_model()
    if model.task != 'detect':
        raise ValueError('Expected an object detection model.')
except Exception as exc:
    st.error(f'Model loading failed: {exc}')
    st.stop()
with st.sidebar:
    st.subheader('Model classes')
    for idx, name in model.names.items():
        st.write(f'{idx}: {name}')
    st.caption(f'Model size: {MODEL_PATH.stat().st_size / 1024**2:.2f} MiB')
    with st.expander('Reference classroom experiment'):
        st.write('YOLOv8n, 5 epochs, 320 px, 50% training fraction. Reported test precision 60.54%, recall 38.69%, mAP50 39.58%, mAP50–95 18.44%. These reference results apply only to the original experiment, not replacement weights.')

# 4. Upload and predict using the saved model (no retraining).
upload = st.file_uploader('Upload a construction site image', type=['jpg','jpeg','png','webp'])
if upload is None:
    st.info('Upload an image to begin object detection.')
    st.stop()
try:
    with Image.open(io.BytesIO(upload.getvalue())) as source:
        if source.width * source.height > 25_000_000:
            raise ValueError('Please use an image smaller than 25 megapixels.')
        original = ImageOps.exif_transpose(source).convert('RGB')
    with st.spinner('Detecting objects...'):
        start = time.perf_counter()
        result = model.predict(source=original, imgsz=imgsz, conf=conf, iou=iou, device='cpu', verbose=False)[0]
        elapsed = (time.perf_counter()-start)*1000
    annotated = Image.fromarray(result.plot(line_width=2)[:,:,::-1].copy())
except Exception as exc:
    st.error(f'Unable to process image: {exc}')
    st.stop()

# 5. Extract bounding boxes, class names and confidence scores.
columns = ['Object ID','Class ID','Class','Confidence (%)','X Min','Y Min','X Max','Y Max']
records = []
if result.boxes is not None:
    for idx, (xyxy, score, cls) in enumerate(zip(result.boxes.xyxy.cpu().tolist(), result.boxes.conf.cpu().tolist(), result.boxes.cls.cpu().tolist()), 1):
        records.append([idx,int(cls),result.names[int(cls)],score*100,*xyxy])
table = pd.DataFrame(records, columns=columns)
left,right = st.columns(2)
with left:
    st.subheader('Original image')
    st.image(original, use_container_width=True)
with right:
    st.subheader('YOLO detection results')
    st.image(annotated, use_container_width=True)
a,b,c = st.columns(3)
a.metric('Detected objects', len(table))
b.metric('Average confidence', f"{table['Confidence (%)'].mean():.2f}%" if not table.empty else 'N/A')
c.metric('Prediction call time', f'{elapsed:.1f} ms')
if table.empty:
    st.info('No objects detected at the selected threshold. This does not establish that PPE is absent.')
else:
    st.subheader('Object count by category')
    counts = table.groupby('Class').size().rename('Count').sort_values(ascending=False)
    st.bar_chart(counts)
    st.subheader('Individual detection results')
    st.dataframe(table.round(2), hide_index=True, use_container_width=True)

# 6. Download the annotated image, CSV and PDF.
st.subheader('Download results')
image_buffer = io.BytesIO()
annotated.save(image_buffer, format='PNG')
a,b,c = st.columns(3)
a.download_button('Download annotated image', image_buffer.getvalue(), 'ppe_detection.png', 'image/png')
b.download_button('Download CSV results', table.to_csv(index=False).encode('utf-8'), 'ppe_detections.csv', 'text/csv')
try:
    pdf = make_pdf(original, annotated, table, upload.name, conf, iou, elapsed)
    c.download_button('Download PDF report', pdf, 'ppe_detection_report.pdf', 'application/pdf')
except Exception as exc:
    st.warning(f'PDF generation failed: {exc}')
