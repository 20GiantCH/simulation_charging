import pickle
import os

def get_project_root():
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def save_data(data, path="my_file.pkl"):
    # 🔹 **Klasse als .pkl speichern**
    with open(path, "wb") as file:
        pickle.dump(data, file)

    print("Datei gespeichert: " + path)


def load_data(path="my_file.pkl"):
    # 🔹 **Klasse aus .pkl laden**
    with open(path, "rb") as file:
        data = pickle.load(file)
    return data