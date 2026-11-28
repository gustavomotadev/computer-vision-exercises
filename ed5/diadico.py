import cv2
import numpy as np
import matplotlib.pyplot as plt

caminho_imagem1 = 'original1.jpg'
caminho_imagem2 = 'original2.jpg'
caminho_im1_im2 = 'imagens_im1_im2__.jpg'
caminho_combinado_add = 'adicao_saturada__.jpg'
caminho_sinal_sub = 'subtracao_sinal__.jpg'
caminho_sub_dif = 'subtracao_diferenca_absoluta__.jpg'
caminho_regioes = 'regioes_modificadas__.jpg'
caminho_ponderado = 'combinacao_ponderada__.jpg'
caminho_mascara = 'mascara__.jpg'
caminho_final = 'final__.jpg'
caminho_original = 'original_1_2__.jpg'

formato_salvamento = [int(cv2.IMWRITE_JPEG_QUALITY), 98]

def carregar_imagem(caminho):

    imagem = cv2.imread(caminho, cv2.IMREAD_GRAYSCALE)

    if imagem is None:
        print(f'Erro ao abrir a imagem "{caminho}".')
        exit(1)

    return imagem

def legendar_imagem(imagem, legenda, x, y, cor):

    if imagem.dtype.name != 'uint8':
        imagem = double_para_uint8(imagem)

    nova_imagem = imagem.copy()

    cv2.putText(
        nova_imagem, 
        text=legenda, 
        org=(x, y), 
        fontFace=cv2.FONT_HERSHEY_SIMPLEX, 
        fontScale=1.5, 
        color=cor, 
        thickness=1, 
        lineType=cv2.LINE_AA
    )

    return nova_imagem

def uint8_para_double(imagem):

    return imagem.astype(np.float64) / 255.0

def min_max_media(imagem):

    img_min = np.min(imagem)
    img_max = np.max(imagem)
    img_media = np.mean(imagem)

    return img_min, img_max, img_media

def print_cabecalho():

    print(f'Imagem | Largura | Altura | Tipo de Dado | Intensidade Mínima | Intensidade Máxima | Intensidade Média')

def print_medidas(imagem, indice):

    altura, largura = imagem.shape

    img_min, img_max, img_media = min_max_media(imagem)

    if imagem.dtype.name == 'uint8':
        print(f'{indice:<6} | {largura:<7} | {altura:<6} | {'uint8':12} | {img_min:<18} | {img_max:<18} | {img_media:<17.1f}')
    else:
        print(f'{indice:<6} | {largura:<7} | {altura:<6} | {'double':12} | {img_min:<18.3f} | {img_max:<18.3f} | {img_media:<17.3f}')

def double_para_uint8(imagem):

    return np.round(np.clip(imagem, 0.0, 1.0) * 255).astype(np.uint8)

def normalizar_maximo(imagem):

    maximo_absoluto = max(abs(imagem.min()), abs(imagem.max()))
    normalizada = imagem / maximo_absoluto

    return normalizada

def representacao_sinal(imagem, normalizar=False):

    if normalizar:
        normalizada = normalizar_maximo(imagem)
    else:
        normalizada = imagem

    altura, largura = imagem.shape
    nova_imagem = np.zeros((altura, largura, 3), dtype=np.uint8)

    mascara_positiva = normalizada > 0
    mascara_negativa = normalizada < 0

    canal_R = 2
    canal_G = 1
    canal_B = 0
    nova_imagem[mascara_positiva, canal_R] = (normalizada[mascara_positiva] * 255).astype(np.uint8)
    nova_imagem[mascara_positiva, canal_G] = (normalizada[mascara_positiva] * 255).astype(np.uint8)
    nova_imagem[mascara_negativa, canal_B] = (np.abs(normalizada[mascara_negativa]) * 255).astype(np.uint8)
    nova_imagem[mascara_negativa, canal_G] = (np.abs(normalizada[mascara_negativa]) * 255).astype(np.uint8)
    
    return nova_imagem

def para_rgb(imagem):
    return cv2.cvtColor(imagem, cv2.COLOR_GRAY2BGR)

if __name__ == '__main__':

    # leitura da imagem
    imagem1 = uint8_para_double(carregar_imagem(caminho_imagem1))
    imagem2 = uint8_para_double(carregar_imagem(caminho_imagem2))

    # obter medidas
    altura1, largura1 = imagem1.shape
    tipo1 = imagem1.dtype.name
    img1_min, img1_max, img1_media = min_max_media(imagem1)
    altura2, largura2 = imagem2.shape
    tipo2 = imagem2.dtype.name
    img2_min, img2_max, img2_media = min_max_media(imagem2)

    # imprimir medidas
    print('Imagem Original:\n')
    print_cabecalho()
    print_medidas(imagem1, 1)
    print_medidas(imagem2, 2)

    # apresentar imagens
    legenda_im1 = legendar_imagem(imagem1, 'Imagem I1', 64, 64, 255)
    legenda_im2 = legendar_imagem(imagem2, 'Imagem I2', 64, 64, 255)
    barra_vertical = np.full((altura1, 4, 1), 255, dtype=np.uint8)
    im1_im2 = cv2.hconcat([legenda_im1, barra_vertical, legenda_im2])
    cv2.imwrite(caminho_im1_im2, im1_im2, formato_salvamento)

    # adição
    imagem_adicao = imagem1 + imagem2

    # contar saturados
    contagem_saturados = np.count_nonzero(imagem_adicao > 1)

    # imprimir medidas
    print('\nAdição:\n')
    print_cabecalho()
    print_medidas(imagem_adicao, '1+2')
    print(f'\nNúmero de pixels saturados = {contagem_saturados}.')

    # gerar representação saturada
    adicao_clamped = np.clip(imagem_adicao, 0.0, 1.0)
    legenda_add_clamp = legendar_imagem(adicao_clamped, 'Adição Saturada', 64, 64, 255)
    combinado_adicao = cv2.hconcat([im1_im2, barra_vertical, legenda_add_clamp])
    cv2.imwrite(caminho_combinado_add, combinado_adicao, formato_salvamento)

    # subtração
    imagem_subtracao = imagem1 - imagem2

    # obter medidas
    sub_min = np.min(imagem_subtracao)
    sub_max = np.max(imagem_subtracao)
    contagem_negativos = np.count_nonzero(imagem_subtracao < 0)
    contagem_positivos = np.count_nonzero(imagem_subtracao > 0)

    # apresentar medidas
    print('\nSubtração:\n')
    print('Intensidade Mínima | Intensidade Máxima | Pixels Negativos | Pixels Positivos')
    print(f'{sub_min:<18.3f} | {sub_max:<18.3f} | {contagem_negativos:<16} | {contagem_positivos:<16}')

    # representação da imagem com sinal
    sinal_subtracao = representacao_sinal(imagem_subtracao, True)
    legenda_sinal_sub = legendar_imagem(sinal_subtracao, 'Subtração com Sinal Normalizada', 64, 64, (255, 255, 255))
    cv2.imwrite(caminho_sinal_sub, legenda_sinal_sub, formato_salvamento)

    # diferença absoluta normalizada
    imagem_dif_abs = normalizar_maximo(np.abs(imagem_subtracao))

    # preparar imagens
    legenda_dif_abs = legendar_imagem(imagem_dif_abs, 'Diferença Absoluta Normalizada', 64, 64, 255)
    linha1 = para_rgb(im1_im2)
    barra_horizontal_g = np.full((4, linha1.shape[1], 1), 255, dtype=np.uint8)
    linha2 = cv2.hconcat([legenda_sinal_sub, para_rgb(barra_vertical), para_rgb(legenda_dif_abs)])
    combinado_sub_dif = cv2.vconcat([linha1, para_rgb(barra_horizontal_g), linha2])
    cv2.imwrite(caminho_sub_dif, combinado_sub_dif, formato_salvamento)

    # limiares utilizados
    limiar1 = 25
    limiar2 = 105

    # limiarização
    _, dif_abs_limiar = cv2.threshold(imagem_dif_abs, limiar1/255, 1.0, cv2.THRESH_BINARY)

    # preparação das imagens
    legenda_dif_abs_limiar = legendar_imagem(dif_abs_limiar, f'Regiões Modificadas (Limiar {limiar1/255:.3f})', 64, 64, 255)
    combinado_regioes = cv2.hconcat([legenda_dif_abs, barra_vertical, legenda_dif_abs_limiar])
    cv2.imwrite(caminho_regioes, combinado_regioes, formato_salvamento)

    # combinação ponderada
    alpha1 = 0.25
    alpha2 = 0.5
    alpha3 = 0.75
    imagem_ponderada1 = np.clip((alpha1*imagem1) + ((1-alpha1)*imagem2), 0.0, 1.0)
    imagem_ponderada2 = np.clip((alpha2*imagem1) + ((1-alpha2)*imagem2), 0.0, 1.0)
    imagem_ponderada3 = np.clip((alpha3*imagem1) + ((1-alpha3)*imagem2), 0.0, 1.0)

    # preparação das imagens
    legenda_ponderada1 = legendar_imagem(imagem_ponderada1, f'Combinação Ponderada (alpha = {alpha1:.2f})', 64, 64, 255)
    legenda_ponderada2 = legendar_imagem(imagem_ponderada2, f'Combinação Ponderada (alpha = {alpha2:.2f})', 64, 64, 255)
    legenda_ponderada3 = legendar_imagem(imagem_ponderada3, f'Combinação Ponderada (alpha = {alpha3:.2f})', 64, 64, 255)
    combinado_ponderado = cv2.hconcat([legenda_ponderada1, barra_vertical, legenda_ponderada2, barra_vertical, legenda_ponderada3])
    cv2.imwrite(caminho_ponderado, combinado_ponderado, formato_salvamento)

    # mascara
    mascara = (imagem1 >= (limiar1/255)) & (imagem1 <= (limiar2/255))
    visualizacao_mascara = (mascara).astype(np.uint8) * 255
    aplicacao_mascara = mascara * imagem1

    # preparação das imagens
    legenda_mascara = legendar_imagem(visualizacao_mascara, 'Máscara', 64, 64, 255)
    legenda_aplicacao = legendar_imagem(aplicacao_mascara, 'Aplicação de Máscara', 64, 64, 255)
    combinado_mascara = cv2.hconcat([legenda_im1, barra_vertical, legenda_mascara, barra_vertical, legenda_aplicacao])
    cv2.imwrite(caminho_mascara, combinado_mascara, formato_salvamento)

    # combinação final de imagens
    linha1 = combinado_adicao
    barra_horizontal_g = np.full((4, linha1.shape[1], 1), 255, dtype=np.uint8)
    linha2 = cv2.hconcat([legenda_dif_abs, barra_vertical, legenda_ponderada2, barra_vertical, legenda_aplicacao])
    combinado_final = cv2.vconcat([linha1, barra_horizontal_g, linha2])
    cv2.imwrite(caminho_final, combinado_final, formato_salvamento)

    # imagens originais lado a lado
    combinado_original = cv2.hconcat([double_para_uint8(imagem1), barra_vertical, double_para_uint8(imagem2)])
    cv2.imwrite(caminho_original, combinado_original, formato_salvamento)
