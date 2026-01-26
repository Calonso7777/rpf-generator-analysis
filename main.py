from scripts.preprocess import unir_dias_data
from scripts.event_detection import detectar_eventos
# Importar más funciones luego

def main():
    carpeta_data = "data"
    dias = ["2022-01-01.csv", "2022-01-02.csv"]
    nombre_salida = "frecuencia_2022_01_01_02.csv"
    df = unir_dias_data(carpeta_data, dias, nombre_salida)

    eventos = detectar_eventos(df, umbral_df=0.05)
    print("Eventos de frecuencia encontrados:", eventos)

    # Aquí podría llamar a simulador HYGOV o cálculo de estatismo etc.

if __name__ == "__main__":
    main()
