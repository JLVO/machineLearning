# app.py
from flask import Flask, jsonify, request
# CORS (Cross-Origin Resource Sharing) es necesario para que el frontend de React
# pueda comunicarse con el backend de Flask, ya que se ejecutan en puertos diferentes.
from flask_cors import CORS
import joblib
import numpy as np


# Inicializamos la aplicación Flask.
app = Flask(__name__)
# Habilitamos CORS para todas las rutas.
CORS(app)

# Cargamos el modelo que exportamos desde Colab.
try:
    modelo = joblib.load('./modelo_consumo.joblib')
except FileNotFoundError:
    print("Error: El archivo del modelo 'modelo_consumo.joblib' no se encontró.")
    print("Asegúrate de haberlo subido a la misma carpeta que 'app.py'.")
    exit()



# Definimos la ruta de la API para la predicción.
@app.route('/predict', methods=['POST'])
def predict():
    # Obtenemos los datos enviados en formato JSON desde el frontend de React.
    data = request.json
    mes = data['mes']
    anio = data['anio']
   
    # Creamos un array de NumPy con los datos de entrada, en el formato que espera el modelo.
    # El método .reshape(1, -1) asegura que el array tenga la forma correcta para la predicción.
    try:
        mes = int(mes)
        anio = int(anio)
    except ValueError:
        return jsonify({'error': 'Los valores de mes y año deben ser números enteros.'}), 400


    features = np.array([[mes, anio]])

    # Realizamos la predicción.
    prediccion = modelo.predict(features)[0]

    # Devolvemos la predicción como una respuesta JSON.
    # Es una buena práctica formatear la respuesta para que sea más legible.
    return jsonify({
        'consumo_estimado': round(prediccion, 2),
        'unidad': 'GWh' # Añadimos la unidad para claridad.
    })

# Punto de entrada para ejecutar el servidor.
if __name__ == '__main__':
    # debug=True activa el modo de depuración, que es útil durante el desarrollo.
    app.run(debug=True, host='0.0.0.0')