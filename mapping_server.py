import cv2
import threading
import os
import torch
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse

# Import du moteur IA LivePortrait
try:
    from ai_engine import PortraitAnimator
except ImportError:
    print("[-] ERREUR : 'ai_engine.py' est introuvable. Vérifiez l'Agent 2.")
    exit()

# ==========================================
# 1. ÉTAT PARTAGÉ & CONFIGURATION
# ==========================================
class EngineState:
    def __init__(self):
        self.lock = threading.Lock()
        self.running = True
        self.frozen = False
        self.capture_requested = False
        self.artwork = "joconde"
        self.output_path = "output/portrait.jpg"
        self.last_frame = None 
        self.valid_artworks = ["joconde", "vangogh", "courbet"]

state = EngineState()
app = FastAPI(title="Artimir API - Final Version")

# ==========================================
# 2. ROUTES API (Contrôle à distance)
# ==========================================

@app.get("/status")
def get_status():
    with state.lock:
        return {
            "running": state.running,
            "frozen": state.frozen,
            "artwork": state.artwork,
            "last_capture": state.output_path if os.path.exists(state.output_path) else None
        }

@app.post("/command/start/{artwork_name}")
def start_artwork(artwork_name: str):
    # Sécurité 1 : Validation du nom de l'œuvre
    if artwork_name not in state.valid_artworks:
        raise HTTPException(status_code=400, detail=f"Artwork '{artwork_name}' inconnu")
    
    with state.lock:
        state.artwork = artwork_name
        state.frozen = False
    print(f"[API] START -> {artwork_name}")
    return {"status": "ok", "action": "start", "artwork": artwork_name}

@app.post("/command/freeze")
def freeze_engine():
    with state.lock:
        state.frozen = True
    print("[API] FREEZE")
    return {"status": "ok", "action": "freeze"}

@app.post("/command/resume")
def resume_engine():
    with state.lock:
        state.frozen = False
    print("[API] RESUME")
    return {"status": "ok", "action": "resume"}

@app.post("/command/capture")
def capture_frame():
    with state.lock:
        state.capture_requested = True
    print("[API] CAPTURE REQUESTED")
    return {"status": "ok", "action": "capture", "file": state.output_path}

@app.get("/capture/file")
def get_capture_file():
    # Sécurité 2 : Vérification de l'existence du fichier avant envoi
    if os.path.exists(state.output_path):
        return FileResponse(state.output_path, media_type="image/jpeg", filename="portrait.jpg")
    raise HTTPException(status_code=404, detail="Portrait non trouvé sur le PC")

@app.post("/command/stop")
def stop_engine():
    with state.lock:
        state.running = False
    print("[API] STOP SERVER")
    return {"status": "ok", "action": "stop"}

def run_server():
    # Écoute sur 0.0.0.0 pour être visible par le Raspberry Pi sur le réseau
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="warning")

# ==========================================
# 3. BOUCLE DE RENDU (Thread Principal)
# ==========================================

def main_loop():
    # A. Initialisation IA
    try:
        animator = PortraitAnimator()
    except Exception as e:
        print(f"[-] Erreur Init IA : {e}")
        return

    # B. Chargement et mise en cache des images sources
    artworks_files = {
        "joconde": "joconde.jpg",
        "vangogh": "vangogh.jpg",
        "courbet": "courbet.jpg"
    }
    artworks_cache = {}
    for name, path in artworks_files.items():
        img = cv2.imread(path)
        if img is not None:
            artworks_cache[name] = img
            print(f"[INIT] {path} chargé.")
        else:
            print(f"[ALERTE] Fichier manquant : {path}")

    # C. Préparation Webcam
    cap = cv2.VideoCapture(0)
    
    # D. Démarrage API
    threading.Thread(target=run_server, daemon=True).start()

    current_artwork_name = None
    source_img = None

    print("\n[MOTEUR] Serveur Mapping prêt. En attente du Raspberry Pi...")

    while True:
        with state.lock:
            if not state.running: break
            target_artwork = state.artwork
            is_frozen = state.frozen
            capture_req = state.capture_requested

        # Switch d'œuvre dynamique
        if target_artwork != current_artwork_name:
            raw_source = artworks_cache.get(target_artwork)
            if raw_source is not None:
                source_img = cv2.resize(raw_source, (512, 512))
                animator.source_feature = None # Force le recalcul IA pour la nouvelle œuvre
                current_artwork_name = target_artwork
                print(f"[MOTEUR] Bascule sur : {target_artwork}")

        ret, frame = cap.read()
        if not ret: break
        frame = cv2.flip(frame, 1)

        # Inférence IA
        if source_img is not None:
            if not is_frozen:
                driving_resized = cv2.resize(frame, (512, 512))
                # Appel réel à PortraitAnimator
                final_frame = animator.generate_frame(source_img, driving_resized)
                
                with state.lock:
                    state.last_frame = final_frame.copy()
            else:
                # Mode Freeze : On réaffiche la dernière image calculée
                with state.lock:
                    final_frame = state.last_frame if state.last_frame is not None else frame
        else:
            final_frame = frame

        # Enregistrement du portrait
        if capture_req:
            if not os.path.exists("output"): os.makedirs("output")
            cv2.imwrite(state.output_path, final_frame)
            print(f"[PHOTO] Portrait enregistré dans {state.output_path}")
            with state.lock:
                state.capture_requested = False

        # Sortie vidéo locale sur le PC (pour monitoring)
        cv2.imshow("ARTIMIR - SERVEUR GPU", final_frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("[MOTEUR] Arrêt proprement effectué.")

if __name__ == "__main__":
    main_loop()