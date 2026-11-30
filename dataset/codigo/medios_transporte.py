# =====================================================================
# Copiar solo las clases de MEDIOS DE TRANSPORTE (tierra, agua y aire)
# desde la carpeta con las 1000 clases a una carpeta nueva.
#
# USO: revisa ORIGEN y DESTINO y ejecuta:  python medios_transporte.py
# =====================================================================

import os
import shutil

ORIGEN = r"C:\Users\mcaja\OneDrive\Escritorio\ProyectoVC"
DESTINO = r"C:\Users\mcaja\OneDrive\Escritorio\transporte"

tierra = ["ambulance", "amphibian", "beach_wagon", "bicycle_built_for_two", "bobsled",
          "bullet_train", "cab", "convertible", "dogsled", "electric_locomotive", "fire_engine",
          "forklift", "freight_car", "garbage_truck", "go_kart", "golfcart", "half_track",
          "harvester", "horse_cart", "jeep", "jinrikisha", "limousine", "minibus", "minivan",
          "mobile_home", "model_t", "moped", "motor_scooter", "mountain_bike", "moving_van",
          "oxcart", "passenger_car", "pickup", "police_van", "racer", "recreational_vehicle",
          "school_bus", "snowmobile", "snowplow", "sports_car", "steam_locomotive", "streetcar",
          "tank", "tow_truck", "tractor", "trailer_truck", "tricycle", "trolleybus", "unicycle"]
agua = ["aircraft_carrier", "canoe", "catamaran", "container_ship", "fireboat", "gondola",
        "lifeboat", "liner", "paddlewheel", "pirate", "schooner", "speedboat", "submarine",
        "trimaran", "wreck", "yawl"]
aire = ["airliner", "airship", "space_shuttle", "warplane"]

clases = tierra + agua + aire
os.makedirs(DESTINO, exist_ok=True)

for cl in clases:
    carpeta = os.path.join(ORIGEN, cl)
    if os.path.isdir(carpeta):
        shutil.copytree(carpeta, os.path.join(DESTINO, cl), dirs_exist_ok=True)
        print("Copiada:", cl)
    else:
        print("No existe:", cl)

total = len([d for d in os.listdir(DESTINO) if os.path.isdir(os.path.join(DESTINO, d))])
print("Clases copiadas:", total)
