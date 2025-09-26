import tkinter as tk
from tkinter import ttk, Canvas, Frame
import time
import threading
from datetime import datetime
import cv2
from ultralytics import YOLO
import numpy as np
from PIL import Image, ImageTk
import queue

class AlertaVoxApp:
    def __init__(self, root):
        self.root = root
        self.root.title("AlertaVox - Demo con YOLOv8")
        self.root.geometry("1400x900")
        self.root.configure(bg="#24b810")
        self.root.resizable(True, True)
        
        # Variables de video y YOLO
        self.cap = None
        self.model = None
        self.video_running = False
        self.frame_queue = queue.Queue(maxsize=2)
        
        # Configuración YOLO
        self.CAM_INDEX = 0
        self.MODEL_WEIGHTS = "yolov8n.pt"
        self.CONF_THRES = 0.5
        self.IMG_SIZE = 640
        
        # Variables de la aplicación
        self.recording_seconds = 15
        self.current_alert_index = 3

        # Variables de detección (inicializadas)
        self.detected_persons = 0
        self.detected_students = 0
        self.detected_police = 0
        self.detected_professors = 0
        self.detected_unknown = 0
        
        # Variables de conteo anterior para comparación
        self.last_person_count = 0
        self.last_student_count = 0
        self.last_police_count = 0
        self.last_professor_count = 0
        
        # Lista de narraciones
        self.narrative_texts = [
            {'type': 'alerta', 'text': 'AlertaVox: Deteccion de estudiantes'},
            {'type': 'alerta', 'text': 'AlertaVox: Violencia media'},
            {'type': 'alerta', 'text': 'AlertaVox: Transcripcion de situacion.'},
            {'type': 'alerta', 'text': 'AlertaVox: 2 estudiantes tirando puños en la cafeteria.'},
            {'type': 'alerta', 'text': 'AlertaVox: Envio de mensaje a profesores de seguridad.'},
            {'type': 'error', 'text': 'AlertaVox: Deteccion de Profesor.'},
            {'type': 'alerta', 'text': 'AlertaVox: Violencia alta.'},
            {'type': 'alerta', 'text': 'AlertaVox: Transcripcion de situacion.'},
            {'type': 'error', 'text': 'AlertaVox: Llamada a la policia.'},
            {'type': 'policia', 'text': 'Policia: Emergencia.'},
            {'type': 'alerta', 'text': 'AlertaVox: Comenta la situacion.'},
            {'type': 'policia', 'text': 'Policia: nos dirigimos al lugar.'},
            {'type': 'error', 'text': 'AlertaVox: Deteccion de Profesor.'},
            {'type': 'alerta', 'text': 'AlertaVox: Conflicto resuelto.'}
        ]
        
        self.setup_ui()
        self.init_yolo()
        self.start_timers()
        self.bind_events()
        
    def init_yolo(self):
        """Inicializar YOLO y cámara"""
        try:
            print("Cargando modelo YOLO...")
            self.model = YOLO(self.MODEL_WEIGHTS)
            print("Modelo YOLO cargado exitosamente")
            
            print("Inicializando cámara...")
            self.cap = cv2.VideoCapture(self.CAM_INDEX)
            if not self.cap.isOpened():
                raise RuntimeError(f"No se pudo abrir la cámara {self.CAM_INDEX}")
            
            # Configurar resolución de la cámara
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            
            print("Cámara inicializada exitosamente")
            self.start_video_capture()
            
        except Exception as e:
            print(f"Error inicializando YOLO/Cámara: {e}")
            self.add_system_alert(f"Error: No se pudo inicializar la cámara - {str(e)}", 'error')
    
    def start_video_capture(self):
        """Iniciar captura de video en hilo separado"""
        self.video_running = True
        self.video_thread = threading.Thread(target=self.video_capture_loop, daemon=True)
        self.video_thread.start()
        
        # Iniciar procesamiento de frames
        self.process_video_frames()
    
    def video_capture_loop(self):
        """Loop de captura de video (ejecuta en hilo separado)"""
        while self.video_running and self.cap is not None:
            try:
                ret, frame = self.cap.read()
                if not ret:
                    continue
                
                # Espejo para webcam
                frame = cv2.flip(frame, 1)
                
                # Detección YOLO
                results = self.model.predict(
                    source=frame, 
                    imgsz=self.IMG_SIZE, 
                    conf=self.CONF_THRES, 
                    verbose=False
                )
                
                # Extraer personas detectadas
                persons = []
                r = results[0]
                if r.boxes is not None:
                    for b, c, conf in zip(r.boxes.xyxy, r.boxes.cls, r.boxes.conf):
                        if int(c.item()) == 0:  # 0 = person en COCO
                            x1, y1, x2, y2 = map(int, b.tolist())
                            
                            # Clasificar persona por color de ropa
                            person_type, color = self.classify_person_by_clothing(frame, x1, y1, x2, y2)
                            persons.append((x1, y1, x2, y2, float(conf.item()), person_type, color))
                
                # Dibujar detecciones
                for (x1, y1, x2, y2, conf, person_type, color) in persons:
                    label = f"{person_type.upper()} {conf:.2f}"
                    
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)
                    cv2.putText(frame, label, (x1, max(20, y1-10)),
                              cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                
                # Contador de personas por tipo
                student_count = sum(1 for p in persons if p[5] == "student")
                police_count = sum(1 for p in persons if p[5] == "police")
                professor_count = sum(1 for p in persons if p[5] == "professor")
                unknown_count = sum(1 for p in persons if p[5] == "unknown")
                
                self.detected_persons = len(persons)
                self.detected_students = student_count
                self.detected_police = police_count
                self.detected_professors = professor_count
                self.detected_unknown = unknown_count
                
                # Mostrar contadores en pantalla
                cv2.putText(frame, f"Total: {self.detected_persons}", 
                          (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                cv2.putText(frame, f"Estudiantes: {student_count}", 
                          (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
                cv2.putText(frame, f"Policia: {police_count}", 
                          (10, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 100, 0), 2)
                cv2.putText(frame, f"Profesores: {professor_count}", 
                          (10, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (50, 50, 50), 2)
                
                # Indicadores de AlertaVox
                cv2.putText(frame, "AlertaVox ACTIVO", (10, frame.shape[0]-80),
                          cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                cv2.putText(frame, f"Camara #8 - INEM", (10, frame.shape[0]-55),
                          cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                cv2.putText(frame, "Clasificacion por color de ropa", (10, frame.shape[0]-35),
                          cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 2)
                cv2.putText(frame, "GRABANDO...", (10, frame.shape[0]-10),
                          cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
                
                # Enviar frame a la cola
                if not self.frame_queue.full():
                    self.frame_queue.put(frame)
                    
            except Exception as e:
                print(f"Error en captura de video: {e}")
                time.sleep(0.1)
    
    def process_video_frames(self):
        """Procesar frames de video para mostrar en la interfaz"""
        try:
            if not self.frame_queue.empty():
                frame = self.frame_queue.get()
                
                # Convertir frame para Tkinter
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frame_pil = Image.fromarray(frame_rgb)
                
                # Redimensionar para ajustar al canvas
                canvas_width = self.video_canvas.winfo_width()
                canvas_height = self.video_canvas.winfo_height()
                
                if canvas_width > 1 and canvas_height > 1:
                    try:
                        frame_pil = frame_pil.resize((canvas_width-20, canvas_height-20), Image.Resampling.LANCZOS)
                    except AttributeError:
                        frame_pil = frame_pil.resize((canvas_width-20, canvas_height-20), Image.ANTIALIAS)
                    
                    # Convertir a PhotoImage
                    self.photo = ImageTk.PhotoImage(frame_pil)
                    
                    # Mostrar en canvas
                    self.video_canvas.delete("video_frame")
                    self.video_canvas.create_image(
                        canvas_width//2, canvas_height//2,
                        image=self.photo, anchor="center", tags="video_frame"
                    )
                
                # Verificar cambios en detección para generar alertas automáticas
                self.check_detection_changes()
                
        except Exception as e:
            print(f"Error procesando frame: {e}")
        
        # Programar siguiente procesamiento
        if self.video_running:
            self.root.after(50, self.process_video_frames)  # ~20 FPS
    
    def classify_person_by_clothing(self, frame, x1, y1, x2, y2):
        """
        Clasificar persona basado en el color dominante de su ropa
        Retorna: (tipo_persona, color_bgr)
        """
        try:
            # Extraer región de la persona
            person_roi = frame[y1:y2, x1:x2]
            
            if person_roi.size == 0:
                return "unknown", (128, 128, 128)
            
            # Enfocarse en el torso
            height, width = person_roi.shape[:2]
            torso_start = int(height * 0.2)
            torso_end = int(height * 0.7)
            torso_roi = person_roi[torso_start:torso_end, :]
            
            if torso_roi.size == 0:
                return "unknown", (128, 128, 128)
            
            # Convertir a HSV
            hsv_torso = cv2.cvtColor(torso_roi, cv2.COLOR_BGR2HSV)
            mean_hsv = cv2.mean(hsv_torso)
            h_mean, s_mean, v_mean = mean_hsv[:3]
            
            # Clasificación por HSV
            return self.determine_person_type(h_mean, s_mean, v_mean, torso_roi)
            
        except Exception as e:
            print(f"Error en clasificación de ropa: {e}")
            return "unknown", (128, 128, 128)
    
    def determine_person_type(self, h_mean, s_mean, v_mean, torso_roi):
        WHITE_THRESHOLD_V = 180
        WHITE_THRESHOLD_S = 50
        BLACK_THRESHOLD_V = 80
        BLUE_HUE_RANGE = (100, 130)
        
        if v_mean > WHITE_THRESHOLD_V and s_mean < WHITE_THRESHOLD_S:
            return "student", (255, 255, 255)  
        elif v_mean < BLACK_THRESHOLD_V:
            return "professor", (50, 50, 50)  
        elif BLUE_HUE_RANGE[0] <= h_mean <= BLUE_HUE_RANGE[1] and s_mean > 50:
            return "police", (255, 100, 0)  
        else:
            return self.analyze_bgr_dominant_color(torso_roi)
    
    def analyze_bgr_dominant_color(self, torso_roi):
        try:
            mean_bgr = cv2.mean(torso_roi)
            b_mean, g_mean, r_mean = mean_bgr[:3]
            
            total = b_mean + g_mean + r_mean
            if total > 0:
                b_norm = b_mean / total
                g_norm = g_mean / total
                r_norm = r_mean / total
            else:
                return "unknown", (128, 128, 128)
            
            if b_norm > 0.4 and b_norm > g_norm and b_norm > r_norm:
                return "police", (255, 100, 0)
            elif abs(b_norm - g_norm) < 0.1 and abs(g_norm - r_norm) < 0.1:
                if (b_mean + g_mean + r_mean) / 3 > 120:
                    return "student", (255, 255, 255)
                else:
                    return "professor", (50, 50, 50)
            else:
                avg_intensity = (b_mean + g_mean + r_mean) / 3
                if avg_intensity > 150:
                    return "student", (255, 255, 255)
                elif avg_intensity < 80:
                    return "professor", (50, 50, 50)
                else:
                    return "unknown", (128, 128, 128)
        except Exception as e:
            print(f"Error en análisis BGR: {e}")
            return "unknown", (128, 128, 128)
    
    def check_detection_changes(self):
        if self.detected_persons != self.last_person_count:
            if self.detected_persons > self.last_person_count:
                self.add_system_alert(
                    f"AlertaVox: Nueva persona detectada. Total: {self.detected_persons}", 'alerta')
            elif self.detected_persons < self.last_person_count:
                self.add_system_alert(
                    f"AlertaVox: Persona salió del área. Total: {self.detected_persons}", 'alerta')
        
        if self.detected_students != self.last_student_count:
            if self.detected_students > self.last_student_count:
                self.add_system_alert(
                    f"AlertaVox: Estudiante detectado (ropa blanca). Total estudiantes: {self.detected_students}", 'alerta')
        
        if self.detected_police != self.last_police_count:
            if self.detected_police > self.last_police_count:
                self.add_system_alert(
                    f"AlertaVox: Oficial de policía detectado (ropa azul). Total policía: {self.detected_police}", 'policia')
        
        if self.detected_professors != self.last_professor_count:
            if self.detected_professors > self.last_professor_count:
                self.add_system_alert(
                    f"AlertaVox: Profesor detectado (ropa negra). Total profesores: {self.detected_professors}", 'error')
        
        if self.detected_persons >= 3:
            self.add_system_alert("AlertaVox: Multitud detectada - Activando protocolo de seguridad", 'error')
        
        if self.detected_police > 0 and self.detected_students > 0:
            self.add_system_alert("AlertaVox: Interacción policía-estudiantes detectada", 'policia')
        
        self.last_person_count = self.detected_persons
        self.last_student_count = self.detected_students
        self.last_police_count = self.detected_police
        self.last_professor_count = self.detected_professors
    
    def add_system_alert(self, text, alert_type):
        self.alerts_text.config(state='normal')
        self.add_alert_to_text(text, alert_type)
        self.alerts_text.config(state='disabled')
    
    def setup_ui(self):
        header_frame = Frame(self.root, bg='#c44569', height=50)
        header_frame.pack(fill='x', padx=10, pady=(10, 0))
        header_frame.pack_propagate(False)
        
        header_label = tk.Label(
            header_frame,
            text="AlertaVox - Demo con YOLOv8",
            font=('Arial', 18, 'bold'),
            fg='#00ff88',
            bg='#c44569'
        )
        header_label.pack(pady=10)
        
        main_frame = Frame(self.root, bg='#ff6b9d')
        main_frame.pack(fill='both', expand=True, padx=10, pady=10)
        
        self.video_frame = Frame(main_frame, bg='#000000', relief='raised', bd=2)
        self.video_frame.pack(side='left', fill='both', expand=True, padx=(0, 10))
        
        self.video_canvas = Canvas(
            self.video_frame,
            bg='#333333',
            highlightbackground='#00ff88',
            highlightthickness=2
        )
        self.video_canvas.pack(fill='both', expand=True, padx=10, pady=10)
        
        alerts_frame = Frame(main_frame, bg='#ff6b9d', width=400)
        alerts_frame.pack(side='right', fill='y', padx=(10, 0))
        alerts_frame.pack_propagate(False)
        
        camera_info_frame = Frame(alerts_frame, bg='white', relief='raised', bd=2)
        camera_info_frame.pack(fill='x', pady=(0, 10))
        
        tk.Label(camera_info_frame, text="Video Camara de seguridad", font=('Arial', 10, 'bold'), bg='white').pack(anchor='w', padx=10, pady=2)
        tk.Label(camera_info_frame, text="Camara #8", font=('Arial', 10, 'bold'), bg='white').pack(anchor='w', padx=10, pady=2)
        tk.Label(camera_info_frame, text="Colegio INEM Custodio Garcia Rovira", font=('Arial', 10, 'bold'), bg='white').pack(anchor='w', padx=10, pady=2)
        tk.Label(camera_info_frame, text="YOLOv8 + Clasificación por color de ropa", font=('Arial', 9, 'italic'), bg='white', fg='blue').pack(anchor='w', padx=10, pady=2)
        tk.Label(camera_info_frame, text="Blanco=Estudiante | Azul=Policía | Negro=Profesor", font=('Arial', 8), bg='white', fg='gray').pack(anchor='w', padx=10, pady=2)
        
        status_frame = Frame(alerts_frame, bg='white', relief='raised', bd=2)
        status_frame.pack(fill='x', pady=(0, 10))
        
        self.status_label = tk.Label(status_frame, text="Estado: Inicializando...", font=('Arial', 10, 'bold'), bg='white', fg='orange')
        self.status_label.pack(anchor='w', padx=10, pady=5)
        
        self.persons_label = tk.Label(status_frame, text="Personas detectadas: 0", font=('Arial', 9), bg='white', fg='green')
        self.persons_label.pack(anchor='w', padx=10, pady=1)
        
        self.students_label = tk.Label(status_frame, text="Estudiantes: 0", font=('Arial', 9), bg='white', fg='blue')
        self.students_label.pack(anchor='w', padx=10, pady=1)
        
        self.police_label = tk.Label(status_frame, text="Policía: 0", font=('Arial', 9), bg='white', fg='red')
        self.police_label.pack(anchor='w', padx=10, pady=1)
        
        self.professors_label = tk.Label(status_frame, text="Profesores: 0", font=('Arial', 9), bg='white', fg='purple')
        self.professors_label.pack(anchor='w', padx=10, pady=1)
        
        alerts_panel_frame = Frame(alerts_frame, bg='white', relief='raised', bd=2)
        alerts_panel_frame.pack(fill='both', expand=True)
        
        self.alerts_text = tk.Text(
            alerts_panel_frame,
            font=('Arial', 9),
            bg='white',
            fg='black',
            wrap='word',
            state='disabled',
            height=25
        )
        
        scrollbar = ttk.Scrollbar(alerts_panel_frame, orient='vertical', command=self.alerts_text.yview)
        self.alerts_text.configure(yscrollcommand=scrollbar.set)
        
        self.alerts_text.pack(side='left', fill='both', expand=True, padx=5, pady=5)
        scrollbar.pack(side='right', fill='y')
        
        self.alerts_text.tag_config('alerta', foreground='#00aa00', font=('Arial', 9, 'bold'))
        self.alerts_text.tag_config('error', foreground='#ff0000', font=('Arial', 9, 'bold'))
        self.alerts_text.tag_config('policia', foreground='#0000ff', font=('Arial', 9, 'bold'))
        
        instructions_frame = Frame(self.root, bg='#333333')
        instructions_frame.pack(side='bottom', pady=5)
        
        tk.Label(
            instructions_frame,
            text="ESPACIO: Narración | Q: Salir | Detección automática con YOLOv8",
            font=('Arial', 12),
            fg='#00ff88',
            bg='#333333'
        ).pack(padx=20, pady=10)
        
        self.load_initial_alerts()
    
    def load_initial_alerts(self):
        self.alerts_text.config(state='normal')
        for i in range(3):
            alert = self.narrative_texts[i]
            self.add_alert_to_text(alert['text'], alert['type'])
        self.alerts_text.config(state='disabled')
    
    def add_alert_to_text(self, text, alert_type):
        timestamp = datetime.now().strftime("%H:%M:%S")
        bullet = f"[{timestamp}] ● "
        self.alerts_text.insert('end', bullet + text + '\n', alert_type)
        self.alerts_text.see('end')
    
    def add_narrative_alert(self):
        if self.current_alert_index < len(self.narrative_texts):
            alert = self.narrative_texts[self.current_alert_index]
            self.alerts_text.config(state='normal')
            self.add_alert_to_text(alert['text'], alert['type'])
            self.alerts_text.config(state='disabled')
            self.current_alert_index += 1
    
    def update_recording_time(self):
        self.recording_seconds += 1
        self.root.after(1000, self.update_recording_time)
    
    def update_status(self):
        if self.video_running and self.cap is not None:
            self.status_label.config(text="Estado: ACTIVO - Monitoreando", fg='green')
        else:
            self.status_label.config(text="Estado: INACTIVO", fg='red')
        
        self.persons_label.config(text=f"Personas detectadas: {self.detected_persons}")
        self.students_label.config(text=f"Estudiantes (blanco): {self.detected_students}")
        self.police_label.config(text=f"Policía (azul): {self.detected_police}")
        self.professors_label.config(text=f"Profesores (negro): {self.detected_professors}")
        
        self.root.after(1000, self.update_status)
    
    def start_timers(self):
        self.root.after(1000, self.update_recording_time)
        self.root.after(1000, self.update_status)
    
    def bind_events(self):
        self.root.bind('<KeyPress-space>', lambda e: self.add_narrative_alert())
        self.root.bind('<KeyPress-q>', lambda e: self.cleanup_and_exit())
        self.root.bind('<KeyPress-Q>', lambda e: self.cleanup_and_exit())
        self.root.focus_set()
        self.root.protocol("WM_DELETE_WINDOW", self.cleanup_and_exit)
    
    def cleanup_and_exit(self):
        print("Cerrando aplicación...")
        self.video_running = False
        if self.cap is not None:
            self.cap.release()
        cv2.destroyAllWindows()
        self.root.quit()
        self.root.destroy()

def main():
    print("=== AlertaVox con YOLOv8 ===")
    print("Inicializando aplicación...")
    
    root = tk.Tk()
    
    try:
        app = AlertaVoxApp(root)
        print("Aplicación iniciada. Controles:")
        print("- ESPACIO: Añadir narración")
        print("- Q: Salir")
        print("- La detección es automática")
        
        root.mainloop()
        
    except KeyboardInterrupt:
        print("Aplicación interrumpida por el usuario")
    except Exception as e:
        print(f"Error en la aplicación: {e}")
    finally:
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()