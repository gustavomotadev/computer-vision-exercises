import sys
import cv2

def obter_quadros_tempos(video):

    quadros = []
    tempos = []

    while True:
        retorno, quadro = video.read()
        if not retorno:
            break

        tempo_ms = video.get(cv2.CAP_PROP_POS_MSEC)
        quadros.append(quadro)
        tempos.append(tempo_ms / 1000.0)

    return quadros, tempos

def obter_resolucao(video):

    medidas = {}

    medidas['largura'] = int(video.get(cv2.CAP_PROP_FRAME_WIDTH))
    medidas['altura'] = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))

    return medidas

def leitura_completa_video(video):

    quadros, tempos = obter_quadros_tempos(video)

    medidas = obter_resolucao(video)

    medidas['total_quadros'] = len(quadros)

    medidas['taxa_quadros'] = medidas['total_quadros'] / (tempos[-1] + tempos[1])

    return quadros, tempos, medidas

def imprimir_medidas_video(medidas):

    print(f'Largura | Altura | Taxa de Quadros | Total de Quadros')

    print(f'{medidas['largura']:<7} | {medidas['altura']:<6} | {medidas['taxa_quadros']:<15.2f} | {medidas['total_quadros']:<16}')

if __name__ == '__main__':

    if len(sys.argv) < 2:
        print("Uso: python pose.py <video>")
        exit(1)

    caminho_video = sys.argv[1]

    video_original = cv2.VideoCapture(caminho_video)

    quadros, tempos, medidas = leitura_completa_video(video_original)

    imprimir_medidas_video(medidas)

    video_original.release()