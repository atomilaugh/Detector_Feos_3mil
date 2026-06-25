import os
import certifi

# Parche de certificados: usar el bundle de certifi para evitar errores TLS
os.environ["SSL_CERT_FILE"] = certifi.where()

import base64
import math
import random
import cv2
import numpy as np
import gradio as gr

# Detectores OpenCV nativos
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')


def clamp_percentage(value: float) -> float:
    return float(max(0.0, min(100.0, value)))


class ScoreMapper:
    @staticmethod
    def to_scale_10(percent: float) -> float:
        return round(clamp_percentage(percent) / 10.0, 2)


class FacialHarmonyScorer:
    PHI = 1.618033988749895

    def __init__(self, face, eyes):
        self.face = face
        self.eyes = sorted(eyes, key=lambda e: e[0])[:2]
        self.face_x, self.face_y, self.face_w, self.face_h = face
        self.face_center_x = self.face_x + self.face_w / 2
        self.face_center_y = self.face_y + self.face_h / 2
        self.left_eye, self.right_eye = self._unpack_eye_centers()
        self.ipd = max(abs(self.right_eye[0] - self.left_eye[0]), 1.0)
        self.nose_center = self._estimate_nose_center()
        self.mouth_left, self.mouth_right = self._estimate_mouth_corners()
        self.chin_y = self.face_y + self.face_h

    def _unpack_eye_centers(self):
        if len(self.eyes) < 2:
            raise ValueError('Se requieren dos ojos para calcular métricas.')
        e1, e2 = self.eyes
        c1 = (e1[0] + e1[2] / 2, e1[1] + e1[3] / 2)
        c2 = (e2[0] + e2[2] / 2, e2[1] + e2[3] / 2)
        return c1, c2

    def _estimate_nose_center(self):
        x = (self.left_eye[0] + self.right_eye[0]) / 2
        y = self.face_y + self.face_h * 0.45
        return (x, y)

    def _estimate_mouth_corners(self):
        left = (self.face_x + self.face_w * 0.28, self.face_y + self.face_h * 0.78)
        right = (self.face_x + self.face_w * 0.72, self.face_y + self.face_h * 0.78)
        return left, right

    def compute_symmetry(self) -> float:
        eye_height_diff = abs(self.left_eye[1] - self.right_eye[1])
        eye_sym = 100.0 - min(60.0, (eye_height_diff / self.ipd) * 100.0)

        brow_left_y = self.left_eye[1] - self.face_h * 0.08
        brow_right_y = self.right_eye[1] - self.face_h * 0.08
        brow_sym = 100.0 - min(60.0, (abs(brow_left_y - brow_right_y) / self.ipd) * 100.0)

        nose_x_diff = abs(self.nose_center[0] - self.face_center_x)
        nose_sym = 100.0 - min(80.0, (nose_x_diff / (self.face_w / 2)) * 100.0)

        mouth_height_diff = abs(self.mouth_left[1] - self.mouth_right[1])
        mouth_sym = 100.0 - min(60.0, (mouth_height_diff / self.face_h) * 100.0)

        jaw_sym = 100.0 - min(30.0, (abs(self.face_center_x - self.nose_center[0]) / (self.face_w / 2)) * 100.0)

        values = [eye_sym, brow_sym, nose_sym, mouth_sym, jaw_sym]
        score = sum(values) / len(values)
        return clamp_percentage(score)

    def _proportion_score(self, observed: float, ideal: float) -> float:
        deviation = abs(observed - ideal) / ideal
        return clamp_percentage((1.0 - deviation) * 100.0)

    def compute_proportions(self) -> float:
        nose_width = self.face_w * 0.25
        ratio_nose_face = nose_width / self.face_w
        ratio_height_width = self.face_h / self.face_w
        eye_mean_y = (self.left_eye[1] + self.right_eye[1]) / 2
        mouth_y = (self.mouth_left[1] + self.mouth_right[1]) / 2
        ratio_eyes_mouth = abs(mouth_y - eye_mean_y) / self.face_h
        ratio_eyes_nose = abs(self.nose_center[1] - eye_mean_y) / self.face_h

        scores = [
            self._proportion_score(ratio_nose_face, 0.30),
            self._proportion_score(ratio_height_width, 1.60),
            self._proportion_score(ratio_eyes_mouth, 0.50),
            self._proportion_score(ratio_eyes_nose, 0.25),
        ]
        return clamp_percentage(sum(scores) / len(scores))

    def _golden_closeness(self, observed: float, ideal: float) -> float:
        return clamp_percentage((1.0 - abs(observed - ideal) / ideal) * 100.0)

    def compute_golden_ratio(self) -> float:
        ratio_height_width = self.face_h / self.face_w
        eyes_mouth = abs((self.mouth_left[1] + self.mouth_right[1]) / 2 - (self.left_eye[1] + self.right_eye[1]) / 2)
        nose_chin = self.chin_y - self.nose_center[1]
        ratio_eyes_mouth_nose_chin = eyes_mouth / max(nose_chin, 1.0)

        nose_mouth = abs((self.mouth_left[1] + self.mouth_right[1]) / 2 - self.nose_center[1])
        mouth_chin = self.chin_y - ((self.mouth_left[1] + self.mouth_right[1]) / 2)
        ratio_nose_mouth_mouth_chin = nose_mouth / max(mouth_chin, 1.0)

        scores = [
            self._golden_closeness(ratio_height_width, self.PHI),
            self._golden_closeness(ratio_eyes_mouth_nose_chin, self.PHI),
            self._golden_closeness(ratio_nose_mouth_mouth_chin, self.PHI),
        ]
        return clamp_percentage(sum(scores) / len(scores))

    def compute_final_score(self) -> float:
        symmetry = self.compute_symmetry()
        proportions = self.compute_proportions()
        golden = self.compute_golden_ratio()
        weighted = symmetry * 0.30 + proportions * 0.40 + golden * 0.30
        return clamp_percentage(weighted)

    def metrics(self) -> dict:
        symmetry = self.compute_symmetry()
        proportions = self.compute_proportions()
        golden = self.compute_golden_ratio()
        total = self.compute_final_score()
        return {
            'symmetry': round(symmetry, 2),
            'proportions': round(proportions, 2),
            'golden_ratio': round(golden, 2),
            'harmony_percent': round(total, 2),
            'harmony_score': ScoreMapper.to_scale_10(total),
        }

    def _unpack_eye_centers(self):
        if len(self.eyes) < 2:
            raise ValueError('Se requieren dos ojos para calcular métricas.')
        e1, e2 = self.eyes
        c1 = (e1[0] + e1[2] / 2, e1[1] + e1[3] / 2)
        c2 = (e2[0] + e2[2] / 2, e2[1] + e2[3] / 2)
        return c1, c2

    def _estimate_nose_center(self):
        x = (self.left_eye[0] + self.right_eye[0]) / 2
        y = self.face_y + self.face_h * 0.45
        return (x, y)

    def _estimate_mouth_corners(self):
        left = (self.face_x + self.face_w * 0.28, self.face_y + self.face_h * 0.78)
        right = (self.face_x + self.face_w * 0.72, self.face_y + self.face_h * 0.78)
        return left, right

    def compute_symmetry(self) -> float:
        eye_height_diff = abs(self.left_eye[1] - self.right_eye[1])
        eye_sym = 100.0 - min(60.0, (eye_height_diff / self.ipd) * 100.0)

        brow_left_y = self.left_eye[1] - self.face_h * 0.08
        brow_right_y = self.right_eye[1] - self.face_h * 0.08
        brow_sym = 100.0 - min(60.0, (abs(brow_left_y - brow_right_y) / self.ipd) * 100.0)

        nose_x_diff = abs(self.nose_center[0] - self.face_center_x)
        nose_sym = 100.0 - min(80.0, (nose_x_diff / (self.face_w / 2)) * 100.0)

        mouth_height_diff = abs(self.mouth_left[1] - self.mouth_right[1])
        mouth_sym = 100.0 - min(60.0, (mouth_height_diff / self.face_h) * 100.0)

        jaw_sym = 100.0 - min(30.0, abs(self.face_center_x - self.nose_center[0]) / (self.face_w / 2) * 100.0)

        values = [eye_sym, brow_sym, nose_sym, mouth_sym, jaw_sym]
        score = sum(values) / len(values)
        return clamp_percentage(score)

    def _proportion_score(self, observed: float, ideal: float) -> float:
        deviation = abs(observed - ideal) / ideal
        return clamp_percentage((1.0 - deviation) * 100.0)

    def compute_proportions(self) -> float:
        nose_width = self.face_w * 0.25
        ratio_nose_face = nose_width / self.face_w
        ratio_height_width = self.face_h / self.face_w
        eye_mean_y = (self.left_eye[1] + self.right_eye[1]) / 2
        mouth_y = (self.mouth_left[1] + self.mouth_right[1]) / 2
        ratio_eyes_mouth = abs(mouth_y - eye_mean_y) / self.face_h
        ratio_eyes_nose = abs(self.nose_center[1] - eye_mean_y) / self.face_h

        scores = [
            self._proportion_score(ratio_nose_face, 0.30),
            self._proportion_score(ratio_height_width, 1.60),
            self._proportion_score(ratio_eyes_mouth, 0.50),
            self._proportion_score(ratio_eyes_nose, 0.25),
        ]
        return clamp_percentage(sum(scores) / len(scores))

    def _golden_closeness(self, observed: float, ideal: float) -> float:
        return clamp_percentage((1.0 - abs(observed - ideal) / ideal) * 100.0)

    def compute_golden_ratio(self) -> float:
        ratio_height_width = self.face_h / self.face_w
        eyes_mouth = abs((self.mouth_left[1] + self.mouth_right[1]) / 2 - (self.left_eye[1] + self.right_eye[1]) / 2)
        nose_chin = self.chin_y - self.nose_center[1]
        ratio_eyes_mouth_nose_chin = eyes_mouth / max(nose_chin, 1.0)

        nose_mouth = abs((self.mouth_left[1] + self.mouth_right[1]) / 2 - self.nose_center[1])
        mouth_chin = self.chin_y - ((self.mouth_left[1] + self.mouth_right[1]) / 2)
        ratio_nose_mouth_mouth_chin = nose_mouth / max(mouth_chin, 1.0)

        scores = [
            self._golden_closeness(ratio_height_width, self.PHI),
            self._golden_closeness(ratio_eyes_mouth_nose_chin, self.PHI),
            self._golden_closeness(ratio_nose_mouth_mouth_chin, self.PHI),
        ]
        return clamp_percentage(sum(scores) / len(scores))

    def compute_final_score(self) -> float:
        symmetry = self.compute_symmetry()
        proportions = self.compute_proportions()
        golden = self.compute_golden_ratio()
        weighted = symmetry * 0.30 + proportions * 0.40 + golden * 0.30
        return clamp_percentage(weighted)

    def metrics(self) -> dict:
        symmetry = self.compute_symmetry()
        proportions = self.compute_proportions()
        golden = self.compute_golden_ratio()
        total = self.compute_final_score()
        return {
            'symmetry': round(symmetry, 2),
            'proportions': round(proportions, 2),
            'golden_ratio': round(golden, 2),
            'harmony_percent': round(total, 2),
            'harmony_score': ScoreMapper.to_scale_10(total),
        }


def classify_harmony(score: float) -> dict:
    if score < 4.5:
        category = 'Feo'
    elif score < 7.5:
        category = 'Normal / Promedio'
    else:
        category = 'Bonito'

    messages = {
        'Feo': [
            'Menos mal la belleza es subjetiva, porque objetivamente la ciencia todavía está buscando una explicación para lo tuyo.',
            'No es que estés feo, es que estás configurado en modo \'gráfico de bajo rendimiento\'.',
            'Qué cara tan curiosa... Se nota que la naturaleza experimentó contigo y luego olvidó borrar el borrador.',
            'No solo no ayudas a la vista, sino que abusas de la confianza de los que sí te miramos.',
            'Tienes una belleza tan exótica que todavía no se ha descubierto el planeta de donde eres shrek?.',
            '¿En serio pensaste que con ese rostro ibas a recibir un halago? Admiro tu autoestima, de verdad es inspiradora.',
            'Tu cara es como un poema... pero de terror gótico y en un idioma que nadie quiere aprender.',
            'Hay gente que nace con estrella y gente que nace estrellada. Tú parece que chocaste de frente contra el camión de la estética.',
            'Tienes una belleza abstracta. Tan abstracta que hace falta un microscopio y mucha imaginación para encontrarla.',
            'Es impresionante cómo te alcanza la autoestima para salir a la calle sin máscara y encima esperar un cumplido.',
            'No eres feo, solo eres un gusto extremadamente adquirido. Tipo el café amargo, pero sin la cafeína que te despierta.',
            'Dios te dio salud, porque lo que es diseño de rostro, se lo encargó al pasante que estaba de malas de un viernes por la tarde.',
        ],
        'Normal / Promedio': [
            'Eres como un lunes por la tarde: no le encantas a nadie, pero se puede lidiar contigo sin llorar.',
            'No vas a romper corazones en la calle, pero al menos tampoco vas a romper los espejos.',
            'Estás en el punto perfecto: lo suficientemente normal para no intimidar, y lo suficientemente bien como para que no me dé pena que nos vean juntos.',
            'Si te arreglas un poquito y la luz te da de lado, perfectamente pasas por el protagonista de una serie de bajo presupuesto.',
            'Eres la definición gráfica de \'pasar desapercibido\'. Si te busca la policía, el retrato hablado sería un espacio en blanco.',
            'Lo bueno de tu rostro es que no generas expectativas altas, así que es imposible que decepciones a nadie.',
            'Con una buena pose, el ángulo correcto, filtro de Instagram y la pantalla del celular con el brillo al mínimo, rozas la perfección.',
            'Estás en ese punto donde la gente dice: \'Tiene lo suyo\'. Todavía no descubro qué es \'lo suyo\', pero la intención es lo que cuenta.',
        ],
        'Bonito': [
            'Tienes cara de que cuando pides un favor, te dicen que sí antes de que termines de hablar.',
            'Se nota que tu mamá te hizo con paciencia y con los mejores ingredientes. El resto somos de panadería barata.',
            'Deberías pedirle perdón al resto de la humanidad por quedarte con los genes buenos de la fila.',
            'Tienes esa simetría facial que hace que ver de frente sea un pasatiempo entretenido. Un peligro para la distracción.',
            'Eres perfecto(a) Tu único defecto es que haces que la gente a tu alrededor se vea en resolución de 144p.',
            'Si te tomo una foto, la guardo en la galería en la carpeta de \'Obras de arte que no me pertenecen\'.',
            'Tienes ese tipo de rostro que hace que la gente se gire en la calle a ver si eras alguien famoso.',
            'Definitivamente subiste el promedio de la escala. Menos mal la genética hizo bien su trabajo contigo.',
            '¿No te cansa ir por la vida llamando tanto la atención? Con esa cara deberías pagar impuestos dobles.',
            'Salió increible Honestamente, no encuentro una explicación de por qué estás hablando conmigo en lugar de estar modelando en París.',
            'Si la belleza fuera pecado, tú ya tendrías cadena perpetua sin derecho a fianza.',
        ],
    }

    return {
        'category': category,
        'message': random.choice(messages[category]),
    }


def calcular_simetria_facial(frame):
    try:
        if frame is None:
            return None, "No se detectó cámara. Habilita la webcam y recarga la página.", None

        if not isinstance(frame, np.ndarray):
            try:
                from PIL import Image
                frame = np.array(frame)
            except Exception:
                return None, "Formato de imagen no válido.", None

        if frame.ndim == 3 and frame.shape[2] == 4:
            frame = cv2.cvtColor(frame, cv2.COLOR_RGBA2RGB)
        if frame.ndim == 3:
            gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
        else:
            gray = frame

        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.05, minNeighbors=4, minSize=(60, 60))
        if len(faces) == 0:
            return frame, "No se detectó un rostro. Acércate más a la cámara y procura buena iluminación.", None, None, None, None

        faces = sorted(faces, key=lambda f: f[2] * f[3], reverse=True)
        x, y, w, h = faces[0]
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

        roi_gray = gray[y:y + h, x:x + w]
        roi_color = frame[y:y + h, x:x + w]
        eyes = eye_cascade.detectMultiScale(roi_gray, scaleFactor=1.05, minNeighbors=4, minSize=(20, 20))

        if len(eyes) < 2:
            for (ex, ey, ew, eh) in eyes:
                cv2.circle(roi_color, (int(ex + ew / 2), int(ey + eh / 2)), 6, (255, 0, 0), -1)
            return frame, "Detectado rostro, pero no se encontraron ambos ojos. Ajusta la mirada y la iluminación.", None, None, None, None

        scorer = FacialHarmonyScorer((x, y, w, h), eyes)
        metrics = scorer.metrics()

        for (ex, ey, ew, eh) in eyes[:2]:
            cv2.circle(roi_color, (int(ex + ew / 2), int(ey + eh / 2)), 6, (0, 0, 255), -1)

        metrics_text = (
            f"Harmony Score: {metrics['harmony_score']}/10 ({metrics['harmony_percent']}%)\n"
            f"- Simetría: {metrics['symmetry']}%\n"
            f"- Proporciones: {metrics['proportions']}%\n"
            f"- Proporción Áurea: {metrics['golden_ratio']}%"
        )

        classification = classify_harmony(metrics['harmony_score'])
        analysis_text = (
            f"Categoría: {classification['category']}\n"
            f"{classification['message']}"
        )

        face_img = frame[y:y + h, x:x + w]
        # sort eyes left-to-right for consistent ordering
        eyes_sorted = sorted(list(eyes), key=lambda e: e[0])
        return face_img, metrics_text, analysis_text, metrics, eyes_sorted, (x, y, w, h)

    except Exception as e:
        return frame, f"Error al procesar la imagen: {e}", None, None, None, None


def image_to_base64(img: np.ndarray) -> str:
    _, buffer = cv2.imencode('.png', img)
    return base64.b64encode(buffer).decode('utf-8')


def _make_thumbnail_with_spider(face_img: np.ndarray, eyes:list, thumb_size=(68,68)) -> np.ndarray:
    h, w = face_img.shape[:2]
    # compute basic landmarks relative to face crop
    # eyes: list of (ex,ey,ew,eh) relative to face crop
    centers = []
    for (ex, ey, ew, eh) in (eyes[:2] if len(eyes)>=2 else eyes):
        centers.append((ex + ew/2, ey + eh/2))

    nose = (w*0.5, h*0.45)
    mouth_left = (w*0.28, h*0.78)
    mouth_right = (w*0.72, h*0.78)
    chin = (w*0.5, h*0.98)
    face_corners = [(w*0.08, h*0.16), (w*0.92, h*0.16), (w*0.5, h*0.02)]

    # resize original to thumbnail
    thumb_w, thumb_h = thumb_size
    thumb = cv2.resize(face_img, (thumb_w, thumb_h), interpolation=cv2.INTER_AREA)

    # scale factor
    sx = thumb_w / max(w,1)
    sy = thumb_h / max(h,1)

    # create overlay for semi-transparent lines
    overlay = thumb.copy()

    # helper to scale points
    def s(p):
        return (int(p[0]*sx), int(p[1]*sy))

    # draw nodes
    node_color = (96,165,250)  # blue-ish
    line_color = (60,130,210)

    pts = [s(p) for p in centers]
    pts += [s(nose), s(mouth_left), s(mouth_right), s(chin)]

    # draw lines: connect eyes to nose, eyes to mouth corners, mouth to chin, radial to corners
    try:
        if len(centers) >= 2:
            le = s(centers[0]); re = s(centers[1])
            cv2.line(overlay, le, re, line_color, 1, lineType=cv2.LINE_AA)
            cv2.line(overlay, le, s(nose), line_color, 1, lineType=cv2.LINE_AA)
            cv2.line(overlay, re, s(nose), line_color, 1, lineType=cv2.LINE_AA)
            cv2.line(overlay, le, s(mouth_left), line_color, 1, lineType=cv2.LINE_AA)
            cv2.line(overlay, re, s(mouth_right), line_color, 1, lineType=cv2.LINE_AA)
        # mouth to chin
        cv2.line(overlay, s(mouth_left), s(chin), line_color, 1, lineType=cv2.LINE_AA)
        cv2.line(overlay, s(mouth_right), s(chin), line_color, 1, lineType=cv2.LINE_AA)
        # radial
        for corner in face_corners:
            cv2.line(overlay, s(corner), s(nose), line_color, 1, lineType=cv2.LINE_AA)

        # draw small circles
        for p in pts:
            cv2.circle(overlay, p, 2, node_color, -1, lineType=cv2.LINE_AA)
    except Exception:
        pass

    # blend overlay and thumb for subtle spider effect
    blended = cv2.addWeighted(overlay, 0.9, thumb, 0.1, 0)
    return blended


def process_face_metrics(frame):
    # now calcular_simetria_facial returns extra landmark info
    face_img, harmony_text, analysis_text, metrics, eyes_sorted, face_box = calcular_simetria_facial(frame)

    if metrics is None:
        error_html = (
            "<div style='background:#0f172a;border-radius:28px;padding:24px;color:#f8fafc;max-width:420px;'>"
            f"<div style='font-size:18px;font-weight:800;margin-bottom:12px;color:#f87171;'>Error de escaneo</div>"
            f"<div style='font-size:14px;line-height:1.75;color:#cbd5e1;'>{harmony_text}</div>"
            "</div>"
        )
        return error_html

    confidence = min(100, max(60, int(70 + metrics['harmony_percent'] * 0.2)))
    angle = int(metrics['harmony_score'] * 36)

    # create thumbnail with spider overlay
    try:
        thumb_img = _make_thumbnail_with_spider(face_img, eyes_sorted, thumb_size=(68,68))
        thumb_b64 = image_to_base64(thumb_img)
    except Exception:
        thumb_b64 = image_to_base64(cv2.resize(face_img, (68,68), interpolation=cv2.INTER_AREA))

    report_html = (
        "<div style='background:#0f172a;border-radius:28px;padding:24px;color:#f8fafc;max-width:420px;'>"
        "<div style='display:flex;gap:18px;align-items:center;margin-bottom:22px;'>"
        "<div style='position:relative;width:140px;height:140px;'>"
        f"<div style='width:140px;height:140px;border-radius:50%;background:conic-gradient(#3b82f6 0deg,{angle}deg,#334155 {angle}deg 360deg);display:flex;align-items:center;justify-content:center;'>"
        "<div style='width:108px;height:108px;border-radius:50%;background:#0f172a;display:flex;align-items:center;justify-content:center;'>"
        f"<div style='text-align:center;color:#ffffff;font-size:32px;font-weight:800;'>{metrics['harmony_score']}</div>"
        "</div>"
        "</div>"
        "<div style='position:absolute;bottom:-10px;right:-10px;width:68px;height:68px;border-radius:20px;overflow:hidden;border:2px solid #60a5fa;'>"
        f"<img src=\"data:image/png;base64,{thumb_b64}\" style=\"width:100%;height:100%;object-fit:cover;\"/>"
        "</div>"
        "</div>"
        "<div style='flex:1;'>"
        "<div style='font-size:20px;font-weight:700;color:#ffffff;margin-bottom:4px;'>Harmony Score</div>"
        "<div style='font-size:14px;color:#94a3b8;margin-bottom:16px;'>de 10</div>"
        f"<div style='font-size:13px;color:#cbd5e1;'>Confianza: {confidence}%</div>"
        "</div>"
        "</div>"
        "<div style='background:#111827;border-radius:22px;padding:18px;margin-bottom:18px;'>"
        "<div style='font-size:15px;font-weight:700;color:#38bdf8;margin-bottom:10px;'>Análisis Actual</div>"
        "<div style='font-size:14px;line-height:1.8;color:#e2e8f0;white-space:pre-wrap;'>"
        f"<strong>{analysis_text.splitlines()[0]}</strong><br>"
        f"{'<br>'.join(analysis_text.splitlines()[1:])}"
        "</div>"
        "</div>"
        "<div style='background:#111827;border-radius:22px;padding:18px;'>"
        "<div style='font-size:15px;font-weight:700;color:#38bdf8;margin-bottom:12px;'>Métricas</div>"
        "<div style='display:grid;grid-template-columns:1fr 1fr;gap:10px;color:#e2e8f0;font-size:14px;'>"
        "<div>Simetría</div><div style='text-align:right;'>" + f"{metrics['symmetry']}%" + "</div>"
        "<div>Proporción</div><div style='text-align:right;'>" + f"{metrics['proportions']}%" + "</div>"
        "<div>Golden</div><div style='text-align:right;'>" + f"{metrics['golden_ratio']}%" + "</div>"
        "</div>"
        "</div>"
        "</div>"
    )

    return report_html


def clear_report():
    # restore the right-hand report to the INITIAL_REPORT_HTML instead of clearing it
    return gr.update(value=INITIAL_REPORT_HTML), gr.update(value=None)


# HTML inicial para la tarjeta derecha (valores por defecto)
INITIAL_REPORT_HTML = (
    "<div style='background:#0f172a;border-radius:28px;padding:24px;color:#f8fafc;max-width:420px;'>"
    "<div style='display:flex;gap:18px;align-items:center;margin-bottom:22px;'>"
    "<div style='position:relative;width:140px;height:140px;'>"
    "<div style='width:140px;height:140px;border-radius:50%;background:#1f2937;display:flex;align-items:center;justify-content:center;'>"
    "<div style='width:108px;height:108px;border-radius:50%;background:#0f172a;display:flex;align-items:center;justify-content:center;'>"
    "<div style='text-align:center;color:#9ca3af;font-size:28px;font-weight:800;'>--</div>"
    "</div>"
    "</div>"
    "<div style='position:absolute;bottom:-10px;right:-10px;width:68px;height:68px;border-radius:20px;overflow:hidden;border:2px solid #334155;background:#0f172a;'></div>"
    "</div>"
    "<div style='flex:1;'>"
    "<div style='font-size:20px;font-weight:700;color:#ffffff;margin-bottom:4px;'>Harmony Score</div>"
    "<div style='font-size:14px;color:#94a3b8;margin-bottom:16px;'>de 10</div>"
    "<div style='font-size:13px;color:#cbd5e1;'>Confianza: --%</div>"
    "</div>"
    "</div>"
    "<div style='background:#111827;border-radius:22px;padding:18px;margin-bottom:18px;'>"
    "<div style='font-size:15px;font-weight:700;color:#38bdf8;margin-bottom:10px;'>Análisis Actual</div>"
    "<div style='font-size:14px;line-height:1.8;color:#e2e8f0;white-space:pre-wrap;'>--</div>"
    "</div>"
    "<div style='background:#111827;border-radius:22px;padding:18px;'>"
    "<div style='font-size:15px;font-weight:700;color:#38bdf8;margin-bottom:12px;'>Métricas</div>"
    "<div style='display:grid;grid-template-columns:1fr 1fr;gap:10px;color:#e2e8f0;font-size:14px;'>"
    "<div>Simetría</div><div style='text-align:right;'>--</div>"
    "<div>Proporción</div><div style='text-align:right;'>--</div>"
    "<div>Golden</div><div style='text-align:right;'>--</div>"
    "</div>"
    "</div>"
    "</div>"
)


def build_ui():
    with gr.Blocks() as demo:
        # CSS para armonizar botones/márgenes con la tarjeta derecha
        gr.HTML("""
        <style>
        .gr-button {
            background: #374151 !important;
            color: #f8fafc !important;
            border-radius: 10px !important;
            border: 1px solid #4b5563 !important;
            padding: 12px 24px !important;
            font-weight: 700 !important;
        }
        .gr-button:hover { background: #2563eb !important; color: #fff !important; }
        .gr-row { gap: 12px; }
        </style>
        """)
        with gr.Row():
            with gr.Column(scale=2):
                webcam = gr.Image(sources=["webcam"], type="numpy", label="Cámara Selfie")
                with gr.Row():
                    scan_button = gr.Button("Escanear")
                    clear_button = gr.Button("Limpiar")
            with gr.Column(scale=1):
                gr.Markdown("### Informe de Escaneo")
                report_output = gr.HTML(INITIAL_REPORT_HTML)

        scan_button.click(
            fn=process_face_metrics,
            inputs=[webcam],
            outputs=[report_output],
        )

        clear_button.click(
            fn=clear_report,
            inputs=[],
            outputs=[report_output, webcam],
        )
    return demo


demo = build_ui()

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", 7860)))
