#cv2 (OpenCV) para la cámara y los dibujos, mediapipe para la malla facial y las manos, y deepface para comparar los rostros.
import cv2
import os

# Desactivar optimizaciones innecesarias de TF y logs molestos antes de importar
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2' 

import mediapipe as mp
from deepface import DeepFace

# Ruta de tu carpeta
carpeta_base = r"C:\Users\snnyw\Desktop\reconocimiento facial proyecto\fotos"

# Datos por defecto de los integrantes
datos_base = {
    "chisco": {"nombre": "Chisco", "edad": 16, "altura": "1.75 m", "nacionalidad": "guatemala"},
    "pamela": {"nombre": "Pamela", "edad": 16, "altura": "1.65 m", "nacionalidad": "guatemala"},
    "sol": {"nombre": "Sol", "edad": 16, "altura": "1.67 m", "nacionalidad": "guatemala"},
    "fatima": {"nombre": "Fatima", "edad": 16, "altura": "1.62 m", "nacionalidad": "guatemala"}
}

# ==========================================
# 1. CARGA AUTOMÁTICA DE ARCHIVOS REALES
# ==========================================
lista_integrantes = []

print("=" * 50)
print("🔄 CARGANDO IMÁGENES AUTOMÁTICAMENTE...")
print("=" * 50)

if os.path.exists(carpeta_base):
    for archivo in os.listdir(carpeta_base):
        ruta_completa = os.path.join(carpeta_base, archivo)
        
        # Ignorar si es una carpeta interna
        if os.path.isdir(ruta_completa):
            continue
            
        archivo_minuscula = archivo.lower()
        encontrado = False
        
        # Buscar a quién le pertenece este archivo analizando su nombre
        for clave, info in datos_base.items():
            if clave in archivo_minuscula:
                datos_persona = info.copy()
                datos_persona["archivo"] = ruta_completa
                lista_integrantes.append(datos_persona)
                print(f"✅ Cargado con éxito: '{archivo}' asignado a {info['nombre']}")
                encontrado = True
                break
                
        if not encontrado:
            print(f"❓ Archivo ignorado o no reconocido: '{archivo}'")
else:
    print("❌ ¡La carpeta base no existe!")

print("=" * 50)
print(f"Total de perfiles listos para escanear: {len(lista_integrantes)}")
print("=" * 50)


# ==========================================
# 2. CONFIGURACIONES DE MEDIAPIPE Y CÁMARA
# ==========================================
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode=False, max_num_faces=1, refine_landmarks=True,
    min_detection_confidence=0.5, min_tracking_confidence=0.5
)

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False, max_num_hands=2,
    min_detection_confidence=0.5, min_tracking_confidence=0.5
)

mp_draw = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

contador_frames = 0
datos_mostrar = {"nombre": "Desconocido", "edad": "-", "altura": "-", "nacionalidad": "-"}
frames_restantes_info = 0  
DURACION_PERSISTENCIA = 45 

# ==========================================
# 3. BUCLE PRINCIPAL
# ==========================================
while True:
    ret, frame = cap.read()
    if not ret:
        print("No se pudo acceder a la cámara.")
        break

    contador_frames += 1
    if frames_restantes_info > 0:
        frames_restantes_info -= 1
        
    frame_limpio = frame.copy()
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    
    # --- DETECCIÓN MANOS ---
    results_hands = hands.process(frame_rgb)
    if results_hands.multi_hand_landmarks:
        for hand_landmarks in results_hands.multi_hand_landmarks:
            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

    # --- DETECCIÓN ROSTRO ---
    results_face = face_mesh.process(frame_rgb)
    if results_face.multi_face_landmarks:
        h, w, _ = frame.shape
        face_landmarks = results_face.multi_face_landmarks[0]
        
        mp_draw.draw_landmarks(
            image=frame, landmark_list=face_landmarks, connections=mp_face_mesh.FACEMESH_CONTOURS,
            landmark_drawing_spec=None, connection_drawing_spec=mp_drawing_styles.get_default_face_mesh_contours_style()
        )
        mp_draw.draw_landmarks(
            image=frame, landmark_list=face_landmarks, connections=mp_face_mesh.FACEMESH_TESSELATION,
            landmark_drawing_spec=None, connection_drawing_spec=mp_drawing_styles.get_default_face_mesh_tesselation_style()
        )

        # --- RECONOCIMIENTO FACIAL (Cada 20 cuadros) ---
        if contador_frames % 20 == 0 and len(lista_integrantes) > 0:
            try:
                coincidencias = [] 
                print("\n--- Analizando rostro activo ---")
                
                for persona in lista_integrantes:
                    resultado = DeepFace.verify(
                        img1_path=frame_limpio, img2_path=persona["archivo"], 
                        model_name="Facenet512", detector_backend="skip",
                        enforce_detection=False, distance_metric="cosine"
                    )
                    
                    distancia = resultado["distance"]
                    print(f"-> Probando con {persona['nombre']}. Distancia: {distancia:.3f}")
                    
                    # Umbral óptimo para Facenet512
                    if distancia < 0.60:
                        coincidencias.append((distancia, persona))
                
                if coincidencias:
                    coincidencias.sort(key=lambda x: x[0])
                    mejor_distancia, mejor_persona = coincidencias[0]
                    
                    datos_mostrar = {
                        "nombre": mejor_persona["nombre"], "edad": str(mejor_persona["edad"]),
                        "altura": mejor_persona["altura"], "nacionalidad": mejor_persona["nacionalidad"]
                    }
                    frames_restantes_info = DURACION_PERSISTENCIA 
                    print(f"✅ IDENTIFICADO: {mejor_persona['nombre']}")
                elif frames_restantes_info == 0:
                    datos_mostrar = {"nombre": "Desconocido", "edad": "-", "altura": "-", "nacionalidad": "-"}
                    
            except Exception as e:
                print(f"❌ Error en el escaneo: {e}")

        # Dibujar Tarjeta de Texto
        cx = int(face_landmarks.landmark[1].x * w)
        cy = int(face_landmarks.landmark[1].y * h)

        cv2.rectangle(frame, (cx - 55, cy - 95), (cx + 120, cy - 25), (0, 0, 0), -1)
        cv2.putText(frame, f"Nom: {datos_mostrar['nombre']}", (cx - 50, cy - 80), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1, cv2.LINE_AA)
        cv2.putText(frame, f"Edad: {datos_mostrar['edad']} anos", (cx - 50, cy - 65), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1, cv2.LINE_AA)
        cv2.putText(frame, f"Alt: {datos_mostrar['altura']}", (cx - 50, cy - 50), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1, cv2.LINE_AA)
        cv2.putText(frame, f"Nac: {datos_mostrar['nacionalidad']}", (cx - 50, cy - 35), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1, cv2.LINE_AA)
            
    elif frames_restantes_info == 0:
        datos_mostrar = {"nombre": "Desconocido", "edad": "-", "altura": "-", "nacionalidad": "-"}

    cv2.imshow("Escaner de Rostro y Manos", frame)
    if cv2.waitKey(5) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()