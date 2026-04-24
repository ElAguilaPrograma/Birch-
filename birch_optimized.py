import os
import numpy as np
from PIL import Image
from sklearn.cluster import Birch
from sklearn.preprocessing import MinMaxScaler
import time

def process_image():
    start_time = time.time()
    print("Cargando imagen...")
    script_dir = os.path.dirname(os.path.abspath(__file__))
    image_path = os.path.join(script_dir, 'landsat-satellite-image-dry-valleys.jpg')

    # Abrir la imagen en modo RGB
    img = Image.open(image_path).convert('RGB')
    width, height = img.size
    
    # IMPORTANTE 1: La imagen tiene casi 40 MILLONES de píxeles. 
    # BIRCH tardará muchísimo debido a la fase de agrupamiento jerárquico final.
    # Para la prueba, reduciremos la imagen a un tamaño más manejable.
    scale_factor = 0.1 # Reducir al 10%
    new_width, new_height = int(width * scale_factor), int(height * scale_factor)
    print(f"Resolución original: {width}x{height} píxeles.")
    print(f"Redimensionando a: {new_width}x{new_height} píxeles para el análisis inicial...")
    img_resized = img.resize((new_width, new_height))

    # Extraer coordenadas y colores (x, y, R, G, B)
    print("Extrayendo características...")
    x_coords, y_coords = np.meshgrid(np.arange(new_width), np.arange(new_height))
    colors = np.array(img_resized).reshape(-1, 3)
    datos = np.column_stack((x_coords.flatten(), y_coords.flatten(), colors))

    print("Normalizando y ponderando los datos...")
    # IMPORTANTE 2: x y "y" llegan a miles, mientras que RGB solo a 255. 
    # El paper soluciona esto recomendando pre-procesar, normalizar y aplicar "weights" (pesos).
    scaler = MinMaxScaler()
    datos_escalados = scaler.fit_transform(datos)

    # Darle mayor peso visual a los colores (RGB) frente a las coordenadas x,y
    pesos = np.array([0.2, 0.2, 1.0, 1.0, 1.0]) 
    datos_ponderados = datos_escalados * pesos

    # IMPORTANTE 3: Con los datos en escala de ~0.0 a 1.0, un threshold de 0.5 
    # habría sido enorme, o de 0.05 creará un número saludable de sub-clústeres.
    print("Configurando y ejecutando BIRCH...")
    modelo_birch = Birch(threshold=0.05, n_clusters=3, branching_factor=50)
    modelo_birch.fit(datos_ponderados)

    etiquetas = modelo_birch.labels_
    print("¡Agrupamiento completado!")
    print(f"Total de píxeles procesados: {len(etiquetas)}")
    
    # Crear una imagen coloreada para visualizar los clústeres
    # Asignamos colores básicos a los clústeres encontrados (ej. Rojo, Verde, Azul)
    colores_cluster = np.array([
        [255, 0, 0],   # Clúster 0
        [0, 255, 0],   # Clúster 1
        [0, 0, 255]    # Clúster 2
    ], dtype=np.uint8)
    
    imagen_resultante_rgb = colores_cluster[etiquetas].reshape(new_height, new_width, 3)
    img_out = Image.fromarray(imagen_resultante_rgb)
    
    out_path = os.path.join(script_dir, 'resultado_birch.jpg')
    img_out.save(out_path)
    print(f"Imagen con clústeres guardada en: {out_path}")
    print(f"Tiempo total: {time.time() - start_time:.2f} segundos")

if __name__ == '__main__':
    process_image()
