import os
import glob
import numpy as np
import cv2
from mtcnn import MTCNN
from tensorflow.keras.models import load_model


class FaceRecognitionDL:
    def __init__(self, model_path="facenet_keras.h5"):
        """Initialiser detecteur MTCNN et modèle FaceNet/ArcFace."""
        self.detector = MTCNN()
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"Model file not found: {model_path}. Download FaceNet Keras .h5 and place it there."
            )
        self.model = load_model(model_path)
        self.database = []
        self.labels = []

    def detect_face(self, image):
        """Détecter le visage et renvoyer un crop 160x160 RGB."""
        if image is None:
            return None

        if image.ndim == 2 or image.shape[2] == 1:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        elif image.shape[2] == 4:
            image = cv2.cvtColor(image, cv2.COLOR_BGRA2RGB)
        else:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        results = self.detector.detect_faces(image)
        if not results:
            return None

        # Choisir la détection la plus large (probabilité la plus haute + area)
        best = max(results, key=lambda x: x["confidence"])
        x, y, w, h = best["box"]
        x, y = max(0, x), max(0, y)
        w, h = max(1, w), max(1, h)

        face = image[y : y + h, x : x + w]
        face = cv2.resize(face, (160, 160))
        return face

    def extract_embedding(self, face):
        """Extraire embedding 128/512 avec le modèle pré-entraîné."""
        if face is None:
            return None
        face = face.astype("float32")

        # FaceNet standard preprocessing
        mean, std = face.mean(), face.std()
        if std == 0:
            std = 1e-10
        face = (face - mean) / std
        face = np.expand_dims(face, axis=0)

        embedding = self.model.predict(face)
        embedding = embedding[0]
        embedding = embedding / np.linalg.norm(embedding)
        return embedding

    def build_database(self, dataset_path):
        """Construire base embeddings à partir de dataset/personne/images.*"""
        self.database = []
        self.labels = []

        if not os.path.isdir(dataset_path):
            raise FileNotFoundError(f"Dataset path non trouvé: {dataset_path}")

        for person_dir in sorted(os.listdir(dataset_path)):
            person_path = os.path.join(dataset_path, person_dir)
            if not os.path.isdir(person_path):
                continue

            image_paths = []
            for ext in ["*.jpg", "*.jpeg", "*.png", "*.bmp"]:
                image_paths.extend(glob.glob(os.path.join(person_path, ext)))

            for img_path in image_paths:
                img = cv2.imread(img_path)
                if img is None:
                    continue

                face = self.detect_face(img)
                if face is None:
                    continue

                emb = self.extract_embedding(face)
                if emb is None:
                    continue

                self.database.append(emb)
                self.labels.append(person_dir)

        if not self.database:
            raise RuntimeError("Aucun embedding construit : vérifiez le dataset et la détection du visage")

        self.database = np.vstack(self.database)

    def cosine_similarity(self, emb1, emb2):
        """Calculer similarité cosinus (valeur 0..1, 1 = identique)."""
        emb1 = np.asarray(emb1, dtype="float32")
        emb2 = np.asarray(emb2, dtype="float32")
        dot = np.dot(emb1, emb2)
        norm = np.linalg.norm(emb1) * np.linalg.norm(emb2)
        if norm == 0:
            return 0
        return dot / norm

    def euclidean_distance(self, emb1, emb2):
        """Calculer distance euclidienne."""
        emb1 = np.asarray(emb1, dtype="float32")
        emb2 = np.asarray(emb2, dtype="float32")
        return np.linalg.norm(emb1 - emb2)

    def recognize(self, image_path, threshold=0.8, metric="euclidean"):
        """Reconnaître un visage et comparer aux embeddings de la base."""
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image non trouvée: {image_path}")

        query_img = cv2.imread(image_path)
        if query_img is None:
            raise RuntimeError(f"Impossible de charger l'image: {image_path}")

        query_face = self.detect_face(query_img)
        if query_face is None:
            return "Unknown", None, "No face detected"

        query_emb = self.extract_embedding(query_face)
        if query_emb is None:
            return "Unknown", None, "Embedding failed"

        best_score = None
        best_label = "Unknown"

        for idx, db_emb in enumerate(self.database):
            if metric == "euclidean":
                score = self.euclidean_distance(query_emb, db_emb)
                # pour euclidienne score bas est bon
                if best_score is None or score < best_score:
                    best_score = score
                    best_label = self.labels[idx]
            else:
                similarity = self.cosine_similarity(query_emb, db_emb)
                score = 1.0 - similarity
                if best_score is None or score < best_score:
                    best_score = score
                    best_label = self.labels[idx]

        if best_score is None:
            return "Unknown", None, "No database entries"

        decision = "Match" if best_score <= threshold else "No Match"
        return best_label, float(best_score), decision


def main():
    dataset = "dataset"
    test_image = "test.jpg"

    print("Initialisation du modèle...")
    model = FaceRecognitionDL(model_path="facenet_keras.h5")

    print("Construction de la base d'embeddings...")
    model.build_database(dataset)

    print("Reconnaissance en cours (euclidienne)...")
    label, distance, decision = model.recognize(test_image, threshold=0.8, metric="euclidean")

    print("\nRésultat (Euclidienne) :")
    print("Identité :", label)
    print("Distance :", distance)
    print("Décision :", decision)

    print("\nReconnaissance en cours (cosine)...")
    label, distance, decision = model.recognize(test_image, threshold=0.3, metric="cosine")

    print("\nRésultat (Cosine) :")
    print("Identité :", label)
    print("Distance (1-cos) :", distance)
    print("Décision :", decision)


if __name__ == "__main__":
    main()
