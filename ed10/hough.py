import cv2
import numpy as np
import matplotlib.pyplot as plt

caminho_imagem = '00_original.jpg'
caminho_original_cinza = '01_original_cinza__.jpg'
caminho_cinza_canny = '02_cinza_canny__.jpg'
caminho_heatmap_hough = '03_heatmap_hough__.jpg'
caminho_heatmap_picos = '04_heatmap_picos__.jpg'
caminho_retas_canny_hough = '05_retas_canny_hough__.jpg'
caminho_retas_limiares = '06_retas_limiares__.jpg'
caminho_retas_resolucoes = '07_retas_resolucoes__.jpg'
caminho_heatmap_res_2x = '08_heatmap_res_2x__.jpg'
caminho_heatmap_res_4x = '09_heatmap_res_4x__.jpg'
caminho_heatmap_canny_piorado = '10_heatmap_canny_piorado__.jpg'
caminho_retas_canny_piorado = '11_retas_canny_piorado__.jpg'
caminho_reta_unica = '12_reta_unica__.jpg'

formato_salvamento = [int(cv2.IMWRITE_JPEG_QUALITY), 98]


def carregar_imagem_rgb(caminho):

    imagem_bgr = cv2.imread(caminho, cv2.IMREAD_COLOR)

    if imagem_bgr is None:
        print(f'Erro ao abrir a imagem "{caminho}".')
        exit(1)

    imagem_rgb = cv2.cvtColor(imagem_bgr, cv2.COLOR_BGR2RGB)

    return imagem_rgb


def salvar_imagem_rgb(caminho, imagem_rgb, parametros=None):

    if parametros is None:
        parametros = formato_salvamento

    if imagem_rgb.ndim == 3 and imagem_rgb.shape[2] == 3:
        imagem_bgr = cv2.cvtColor(imagem_rgb, cv2.COLOR_RGB2BGR)
        cv2.imwrite(caminho, imagem_bgr, parametros)
    else:
        cv2.imwrite(caminho, imagem_rgb, parametros)


def legendar_imagem(imagem, legenda, x, y, cor):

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


def para_rgb(imagem):

    if imagem.ndim == 2:
        return cv2.cvtColor(imagem, cv2.COLOR_GRAY2RGB)

    return imagem.copy()


def h_concat(lista_imagens):

    altura = lista_imagens[0].shape[0]
    canais = lista_imagens[0].shape[2] if lista_imagens[0].ndim == 3 else 1
    dtype = lista_imagens[0].dtype

    if canais == 1:
        barra_vertical = np.full((altura, 4, 1), 255, dtype=dtype) if lista_imagens[0].ndim == 3 else np.full((altura, 4), 255, dtype=dtype)
    else:
        barra_vertical = np.full((altura, 4, canais), 255, dtype=dtype)

    nova_lista = [lista_imagens[0]]

    for i in range(1, len(lista_imagens)):
        nova_lista.extend([barra_vertical, lista_imagens[i]])

    return cv2.hconcat(nova_lista)


def v_concat(lista_imagens):

    largura = lista_imagens[0].shape[1]
    canais = lista_imagens[0].shape[2] if lista_imagens[0].ndim == 3 else 1
    dtype = lista_imagens[0].dtype

    if canais == 1:
        barra_horizontal = np.full((4, largura, 1), 255, dtype=dtype) if lista_imagens[0].ndim == 3 else np.full((4, largura), 255, dtype=dtype)
    else:
        barra_horizontal = np.full((4, largura, canais), 255, dtype=dtype)

    nova_lista = [lista_imagens[0]]

    for i in range(1, len(lista_imagens)):
        nova_lista.extend([barra_horizontal, lista_imagens[i]])

    return cv2.vconcat(nova_lista)


def hv_concat(imagens):

    linhas_concat = []

    for l in imagens:
        linhas_concat.append(h_concat(l))

    return v_concat(linhas_concat)


def print_cabecalho(colunas=None):

    if colunas is None:
        print(f'Largura | Altura | Canais | Tipo de Dado | Total de Pixels')
    else:
        print(' | '.join(colunas))


def print_medidas_imagem(imagem):

    altura, largura = imagem.shape[:2]
    canais = imagem.shape[2] if imagem.ndim == 3 else 1
    tipo_dado = imagem.dtype.name
    total_pixels = largura * altura

    print(f'{largura:<7} | {altura:<6} | {canais:<6} | {tipo_dado:<12} | {total_pixels:<15}')


def imprimir_matriz(matriz, titulo):

    print(f'\n{titulo}:\n')
    print(' ' + np.array2string(
        matriz,
        precision=4,
        suppress_small=True,
        sign='+',
        separator=' '
    ).replace('[', '|').replace(']', '|')[1:-1] + ' ')


def calcular_transformada_hough(imagem_bordas, resolucao_rho=1.0, resolucao_theta_graus=1.0):

    altura, largura = imagem_bordas.shape[:2]
    rho_max = float(np.ceil(np.hypot(largura, altura)))
    rho_min = -rho_max

    valores_rho = np.arange(rho_min, rho_max + resolucao_rho, resolucao_rho, dtype=np.float64)
    valores_theta_graus = np.arange(0.0, 180.0, resolucao_theta_graus, dtype=np.float64)
    valores_theta_rad = np.deg2rad(valores_theta_graus)

    num_rho = len(valores_rho)
    num_theta = len(valores_theta_graus)

    acumulador = np.zeros((num_rho, num_theta), dtype=np.int32)

    coords_v, coords_u = np.where(imagem_bordas > 0)

    if len(coords_u) > 0:
        cos_t = np.cos(valores_theta_rad)[None, :]
        sin_t = np.sin(valores_theta_rad)[None, :]
        u_col = coords_u[:, None].astype(np.float64)
        v_col = coords_v[:, None].astype(np.float64)

        rho_calc = u_col * cos_t + v_col * sin_t
        indices_rho = np.rint((rho_calc - rho_min) / resolucao_rho).astype(np.int32)
        indices_rho = np.clip(indices_rho, 0, num_rho - 1)

        for idx_t in range(num_theta):
            contagem = np.bincount(indices_rho[:, idx_t], minlength=num_rho)
            acumulador[:, idx_t] += contagem.astype(np.int32)

    return {
        'acumulador': acumulador,
        'valores_rho': valores_rho,
        'valores_theta_graus': valores_theta_graus,
        'valores_theta_rad': valores_theta_rad,
        'rho_min': rho_min,
        'rho_max': rho_max,
        'theta_min': 0.0,
        'theta_max': 180.0,
        'resolucao_rho': float(resolucao_rho),
        'resolucao_theta_graus': float(resolucao_theta_graus),
        'resolucao_theta_rad': float(np.deg2rad(resolucao_theta_graus))
    }


def gerar_heatmap_hough(
    acumulador,
    valores_rho,
    valores_theta_graus,
    titulo,
    nome_arquivo,
    indices_destaque=None
):

    fig, ax = plt.subplots(figsize=(10, 8), dpi=100, facecolor='white')
    ax.set_facecolor('white')

    theta_min = float(valores_theta_graus[0])
    theta_max = float(valores_theta_graus[-1])
    rho_min = float(valores_rho[0])
    rho_max = float(valores_rho[-1])

    im = ax.imshow(
        acumulador,
        aspect='auto',
        origin='lower',
        extent=[theta_min, theta_max, rho_min, rho_max],
        cmap='pink',
        interpolation='nearest'
    )

    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label('Votos', color='black', fontsize=12)
    cbar.ax.tick_params(colors='black')

    if indices_destaque is not None and len(indices_destaque) > 0:
        pts_theta = []
        pts_rho = []
        for idx_rho, idx_theta in indices_destaque:
            if 0 <= idx_rho < len(valores_rho) and 0 <= idx_theta < len(valores_theta_graus):
                pts_theta.append(float(valores_theta_graus[idx_theta]))
                pts_rho.append(float(valores_rho[idx_rho]))

        if len(pts_theta) > 0:
            ax.scatter(
                pts_theta,
                pts_rho,
                s=110,
                facecolors='none',
                edgecolors='cyan',
                linewidths=2.0,
                marker='o',
                zorder=5,
                label='Picos Selecionados'
            )
            ax.legend(loc='upper right', facecolor='white', edgecolor='black')

    ax.set_title(titulo, color='black', fontsize=14)
    ax.set_xlabel('theta (graus)', color='black', fontsize=12)
    ax.set_ylabel('rho (pixels)', color='black', fontsize=12)
    ax.tick_params(colors='black')

    for spine in ax.spines.values():
        spine.set_edgecolor('black')

    plt.tight_layout()
    plt.savefig(nome_arquivo, bbox_inches='tight', pad_inches=0.2, pil_kwargs={'quality': 98})
    plt.close(fig)


def selecionar_picos_hough(
    acumulador,
    valores_rho,
    valores_theta_graus,
    num_picos=None,
    limiar_minimo=None,
    raio_supressao_rho=15,
    raio_supressao_theta=5
):

    acum_trabalho = acumulador.astype(np.float64).copy()
    num_rho, num_theta = acum_trabalho.shape

    if limiar_minimo is not None:
        acum_trabalho[acum_trabalho < limiar_minimo] = 0.0

    picos = []

    while True:
        if num_picos is not None and len(picos) >= num_picos:
            break

        idx_linear = int(np.argmax(acum_trabalho))
        idx_rho, idx_theta = np.unravel_index(idx_linear, acum_trabalho.shape)
        votos = int(acum_trabalho[idx_rho, idx_theta])

        if votos <= 0:
            break

        rho_val = float(valores_rho[idx_rho])
        theta_graus_val = float(valores_theta_graus[idx_theta])
        theta_rad_val = float(np.deg2rad(theta_graus_val))

        picos.append({
            'indice_rho': int(idx_rho),
            'indice_theta': int(idx_theta),
            'rho': rho_val,
            'theta_graus': theta_graus_val,
            'theta_rad': theta_rad_val,
            'votos': votos
        })

        r_ini = max(0, idx_rho - raio_supressao_rho)
        r_fim = min(num_rho, idx_rho + raio_supressao_rho + 1)
        t_ini = max(0, idx_theta - raio_supressao_theta)
        t_fim = min(num_theta, idx_theta + raio_supressao_theta + 1)

        acum_trabalho[r_ini:r_fim, t_ini:t_fim] = 0.0

    picos.sort(key=lambda item: item['votos'], reverse=True)

    for ordem, pico in enumerate(picos, start=1):
        pico['ordem'] = ordem

    return picos


def calcular_inclinacao_reta_opencv(theta_graus):

    # normal da reta tem ângulo theta_graus em relação ao eixo horizontal u.
    # a reta em si é perpendicular à normal, com ângulo (theta_graus + 90) graus.
    inclinacao = (theta_graus + 90.0) % 180.0
    if inclinacao > 90.0:
        inclinacao -= 180.0
    return float(inclinacao)


def desenhar_retas_hough(imagem_rgb, picos, cor=(0, 255, 0), espessura=2):

    imagem_saida = imagem_rgb.copy()
    altura, largura = imagem_saida.shape[:2]
    comprimento = float(largura + altura)

    for pico in picos:
        rho = pico['rho']
        theta = pico['theta_rad']

        a = np.cos(theta)
        b = np.sin(theta)
        u0 = a * rho
        v0 = b * rho

        pt1 = (int(round(u0 + comprimento * (-b))), int(round(v0 + comprimento * (a))))
        pt2 = (int(round(u0 - comprimento * (-b))), int(round(v0 - comprimento * (a))))

        cv2.line(imagem_saida, pt1, pt2, cor, espessura, lineType=cv2.LINE_AA)

    return imagem_saida


def imprimir_tabela_picos(picos, titulo=None):

    if titulo:
        print(f'\n{titulo}:')
    print_cabecalho(['Ordem', 'Idx_rho', 'Idx_theta', 'rho', 'theta_deg', 'Votos'])
    if len(picos) == 0:
        print('Nenhum pico selecionado.')
        return
    for p in picos:
        print(
            f"{p['ordem']:<5} | {p['indice_rho']:<7} | {p['indice_theta']:<9} | "
            f"{p['rho']:<10.2f} | {p['theta_graus']:<9.2f} | {p['votos']:<6}"
        )


def imprimir_tabela_inclinacoes(picos, titulo=None):

    if titulo:
        print(f'\n{titulo}:')
    print_cabecalho(['Ordem', 'rho_normal', 'theta_normal_deg', 'Inclinacao_reta_deg'])
    for p in picos:
        inclinacao = calcular_inclinacao_reta_opencv(p['theta_graus'])
        print(
            f"{p['ordem']:<5} | {p['rho']:<10.2f} | {p['theta_graus']:<16.2f} | {inclinacao:<19.2f}"
        )


if __name__ == '__main__':

    # carregar imagem
    imagem_original = carregar_imagem_rgb(caminho_imagem)
    altura, largura = imagem_original.shape[:2]

    # determinar e apresentar medidas
    print('\nInformações da Imagem Original:')
    print_cabecalho()
    print_medidas_imagem(imagem_original)

    # converter imagem original para tons de cinza
    imagem_cinza = cv2.cvtColor(imagem_original, cv2.COLOR_RGB2GRAY)

    # legendar e combinar
    original_leg = legendar_imagem(imagem_original, 'Original', 64, 64, (0, 0, 0))
    cinza_leg = legendar_imagem(imagem_cinza, 'Escala de Cinza', 64, 64, 0)
    combinado_cinza = h_concat([original_leg, para_rgb(cinza_leg)])
    salvar_imagem_rgb(caminho_original_cinza, combinado_cinza, formato_salvamento)

    # detector de bordas Canny na imagem escala de cinza
    canny_limiar_baixo = 50
    canny_limiar_alto = 150
    canny_tamanho_abertura = 3
    canny_l2_gradiente = False
    imagem_canny = cv2.Canny(
        imagem_cinza,
        canny_limiar_baixo,
        canny_limiar_alto,
        apertureSize=canny_tamanho_abertura,
        L2gradient=canny_l2_gradiente
    )

    # imprimir medidas
    print('\nParâmetros utilizados na detecção de bordas Canny:')
    print(f'Limiar inferior: {canny_limiar_baixo}')
    print(f'Limiar superior: {canny_limiar_alto}')
    print(f'Tamanho da abertura (apertureSize): {canny_tamanho_abertura}')
    print(f'Gradiente L2 (L2gradient): {canny_l2_gradiente}')

    # legendar e combinar
    canny_leg = legendar_imagem(imagem_canny, 'Canny', 64, 64, 255)
    combinado_canny = h_concat([para_rgb(cinza_leg), para_rgb(canny_leg)])
    salvar_imagem_rgb(caminho_cinza_canny, combinado_canny, formato_salvamento)

    # transformada de Hough na imagem Canny
    dados_hough = calcular_transformada_hough(
        imagem_canny,
        resolucao_rho=2.0,
        resolucao_theta_graus=1.0
    )

    # obter medidas
    valores_rho = dados_hough['valores_rho']
    valores_theta_graus = dados_hough['valores_theta_graus']
    matriz_acumuladora = dados_hough['acumulador']
    dimensoes_acumuladora = matriz_acumuladora.shape
    intervalo_rho = (float(valores_rho[0]), float(valores_rho[-1]))
    intervalo_theta = (float(valores_theta_graus[0]), float(valores_theta_graus[-1]))
    resolucao_rho = dados_hough['resolucao_rho']
    resolucao_theta_graus = dados_hough['resolucao_theta_graus']

    # imprimir medidas
    print('\n11.1 Valores discretizados de rho:')
    print(valores_rho)

    print('\n11.2 Valores discretizados de theta (em graus):')
    print(valores_theta_graus)

    imprimir_matriz(matriz_acumuladora, '11.3 Matriz acumuladora (Transformada de Hough)')

    print('\n11.4 Dimensões da matriz acumuladora:', dimensoes_acumuladora)
    print(f'11.5 Intervalo de rho: [{intervalo_rho[0]:.2f}, {intervalo_rho[1]:.2f}]')
    print(f'11.6 Intervalo de theta: [{intervalo_theta[0]:.2f}, {intervalo_theta[1]:.2f}] graus')
    print(
        f'11.7 Resolução utilizada: delta_rho = {resolucao_rho:.4f} px, '
        f'delta_theta = {resolucao_theta_graus:.4f} graus ({dados_hough["resolucao_theta_rad"]:.6f} rad)'
    )

    # heatmap da matriz acumuladora
    gerar_heatmap_hough(
        matriz_acumuladora,
        valores_rho,
        valores_theta_graus,
        'Matriz Acumuladora da Transformada de Hough',
        caminho_heatmap_hough
    )

    # seleção de 5 picos sem limiar
    picos_top5 = selecionar_picos_hough(
        matriz_acumuladora,
        valores_rho,
        valores_theta_graus,
        num_picos=5,
        limiar_minimo=None
    )

    # imprimir medidas dos picos
    imprimir_tabela_picos(picos_top5, '\nPicos selecionados (N = 5, sem limiar)')

    # gerar heatmap marcando picos
    indices_top5 = [(p['indice_rho'], p['indice_theta']) for p in picos_top5]
    gerar_heatmap_hough(
        matriz_acumuladora,
        valores_rho,
        valores_theta_graus,
        'Matriz Acumuladora com Picos Selecionados (N = 5)',
        caminho_heatmap_picos,
        indices_destaque=indices_top5
    )

    # imagem das retas desenhadas
    imagem_retas_top5 = desenhar_retas_hough(imagem_original, picos_top5, cor=(0, 255, 0), espessura=2)

    # legendar e combinar
    retas_top5_leg = legendar_imagem(imagem_retas_top5, 'Retas (N = 5)', 64, 64, (0, 0, 0))
    combinado_retas_hough = h_concat([
        para_rgb(canny_leg),
        retas_top5_leg
    ])
    salvar_imagem_rgb(caminho_retas_canny_hough, combinado_retas_hough, formato_salvamento)

    # imprimir medidas
    imprimir_tabela_inclinacoes(
        picos_top5,
        '\nRelação entre parâmetros da normal e inclinação das retas (N = 5)'
    )

    # influência do limiar de votação
    max_votos = int(np.max(matriz_acumuladora))
    limiar_t1 = int(0.33 * max_votos)
    limiar_t2 = int(0.375 * max_votos)
    limiar_t3 = int(0.5 * max_votos)

    # imprimir medidas
    print(f'\nMaior número de votos na matriz acumuladora (max_votos): {max_votos}')
    print(f'Limiares definidos: limiar_t1 = {limiar_t1}, limiar_t2 = {limiar_t2}, limiar_t3 = {limiar_t3}')

    # selecionar picos para limiares
    picos_t1 = selecionar_picos_hough(matriz_acumuladora, valores_rho, valores_theta_graus, num_picos=None, limiar_minimo=limiar_t1)
    picos_t2 = selecionar_picos_hough(matriz_acumuladora, valores_rho, valores_theta_graus, num_picos=None, limiar_minimo=limiar_t2)
    picos_t3 = selecionar_picos_hough(matriz_acumuladora, valores_rho, valores_theta_graus, num_picos=None, limiar_minimo=limiar_t3)

    # agrupar dados
    listas_limiares = [
        ('limiar_t1', limiar_t1, picos_t1),
        ('limiar_t2', limiar_t2, picos_t2),
        ('limiar_t3', limiar_t3, picos_t3)
    ]

    # imprimir dados
    print('\nResumo por limiar de votação:')
    print_cabecalho(['Lim. Min. Votos', 'Picos Aceitos', 'Linhas Detectadas'])
    for _, lim_val, lista_p in listas_limiares:
        print(f'{lim_val:<15} | {len(lista_p):<13} | {len(lista_p):<17}')

    for rotulo_lim, lim_val, lista_p in listas_limiares:
        imprimir_tabela_picos(lista_p, f'\nPicos para {rotulo_lim} (limiar = {lim_val})')

    # desenhar retas nas 3 imagens
    img_t1 = desenhar_retas_hough(imagem_original, picos_t1, cor=(0, 255, 0), espessura=2)
    img_t2 = desenhar_retas_hough(imagem_original, picos_t2, cor=(0, 255, 0), espessura=2)
    img_t3 = desenhar_retas_hough(imagem_original, picos_t3, cor=(0, 255, 0), espessura=2)

    # legendar e combinar
    img_t1_leg = legendar_imagem(img_t1, f'Retas (min_votos = {limiar_t1})', 64, 64, (0, 0, 0))
    img_t2_leg = legendar_imagem(img_t2, f'Retas (min_votos = {limiar_t2})', 64, 64, (0, 0, 0))
    img_t3_leg = legendar_imagem(img_t3, f'Retas (min_votos = {limiar_t3})', 64, 64, (0, 0, 0))

    combinado_limiares = h_concat([img_t1_leg, img_t2_leg, img_t3_leg])
    salvar_imagem_rgb(caminho_retas_limiares, combinado_limiares, formato_salvamento)

    # influência da resolução de theta (2x e 4x)
    res_theta_quad = resolucao_theta_graus * 4.0
    res_theta_dobro = resolucao_theta_graus * 2.0

    # calcular hough de novo
    hough_4x = calcular_transformada_hough(
        imagem_canny,
        resolucao_rho=resolucao_rho,
        resolucao_theta_graus=res_theta_quad
    )
    hough_2x = calcular_transformada_hough(
        imagem_canny,
        resolucao_rho=resolucao_rho,
        resolucao_theta_graus=res_theta_dobro
    )

    # imprimir medidas
    print('\nDimensões das matrizes acumuladoras por resolução de theta:')
    print_cabecalho(['Configuração', 'Delta_theta (deg)', 'Linhas (rho)', 'Colunas (theta)', 'Dimensões'])
    print(
        f"{'Inicial (1.0x)':<14} | {resolucao_theta_graus:<17.2f} | "
        f"{matriz_acumuladora.shape[0]:<12} | {matriz_acumuladora.shape[1]:<15} | {str(matriz_acumuladora.shape)}"
    )
    print(
        f"{'Resolução 2.0x':<14} | {res_theta_dobro:<17.2f} | "
        f"{hough_2x['acumulador'].shape[0]:<12} | {hough_2x['acumulador'].shape[1]:<15} | {str(hough_2x['acumulador'].shape)}"
    )
    print(
        f"{'Resolução 4.0x':<14} | {res_theta_quad:<17.2f} | "
        f"{hough_4x['acumulador'].shape[0]:<12} | {hough_4x['acumulador'].shape[1]:<15} | {str(hough_4x['acumulador'].shape)}"
    )

    # selecionar picos novamente
    picos_2x = selecionar_picos_hough(
        hough_2x['acumulador'],
        hough_2x['valores_rho'],
        hough_2x['valores_theta_graus'],
        num_picos=5,
        limiar_minimo=None
    )
    picos_4x = selecionar_picos_hough(
        hough_4x['acumulador'],
        hough_4x['valores_rho'],
        hough_4x['valores_theta_graus'],
        num_picos=5,
        limiar_minimo=None
    )

    # imprimir dados
    imprimir_tabela_picos(picos_2x, '\nPicos selecionados (N = 5) - Resolução de theta 2.0x')
    imprimir_tabela_picos(picos_4x, '\nPicos selecionados (N = 5) - Resolução de theta 4.0x')

    # imprimir comparação
    print('\nComparação dos 5 picos entre Resolução Inicial (1.0x), 4.0x e 2.0x:')
    print_cabecalho([
        'Pico',
        'rho_1x', 'theta_1x', 'votos_1x',
        'rho_2x', 'theta_2x', 'votos_2x',
        'rho_4x', 'theta_4x', 'votos_4x'
    ])
    for i in range(5):
        p1 = picos_top5[i] if i < len(picos_top5) else None
        p2 = picos_2x[i] if i < len(picos_2x) else None
        p4 = picos_4x[i] if i < len(picos_4x) else None

        s1 = f"{p1['rho']:<6.2f} | {p1['theta_graus']:<8.2f} | {p1['votos']:<8}" if p1 else f"{'-':<6} | {'-':<8} | {'-':<8}"
        s2 = f"{p2['rho']:<6.2f} | {p2['theta_graus']:<8.2f} | {p2['votos']:<8}" if p2 else f"{'-':<6} | {'-':<8} | {'-':<8}"
        s4 = f"{p4['rho']:<8.2f} | {p4['theta_graus']:<10.2f} | {p4['votos']:<10}" if p4 else f"{'-':<8} | {'-':<10} | {'-':<10}"
        print(f"{i + 1:<4} | {s1} | {s2} | {s4}")

    # desenhar retas nas imagens para resoluções
    img_res_2x = desenhar_retas_hough(imagem_original, picos_2x, cor=(0, 255, 0), espessura=2)
    img_res_4x = desenhar_retas_hough(imagem_original, picos_4x, cor=(0, 255, 0), espessura=2)

    # legendar e combinar
    img_res_2x_leg = legendar_imagem(img_res_2x, 'Resolução 2x Pior', 64, 64, (0, 0, 0))
    img_res_4x_leg = legendar_imagem(img_res_4x, 'Resolução 4x Pior', 64, 64, (0, 0, 0))

    combinado_resolucoes = h_concat([retas_top5_leg, img_res_2x_leg, img_res_4x_leg])
    salvar_imagem_rgb(caminho_retas_resolucoes, combinado_resolucoes, formato_salvamento)

    # gerar heatmaps 2x e 4x
    indices_2x = [(p['indice_rho'], p['indice_theta']) for p in picos_2x]
    gerar_heatmap_hough(
        hough_2x['acumulador'],
        hough_2x['valores_rho'],
        hough_2x['valores_theta_graus'],
        f'Matriz Acumuladora - Resolução theta = {res_theta_dobro:.2f} deg (2.0x)',
        caminho_heatmap_res_2x,
        indices_destaque=indices_2x
    )

    indices_4x = [(p['indice_rho'], p['indice_theta']) for p in picos_4x]
    gerar_heatmap_hough(
        hough_4x['acumulador'],
        hough_4x['valores_rho'],
        hough_4x['valores_theta_graus'],
        f'Matriz Acumuladora - Resolução theta = {res_theta_quad:.2f} deg (4.0x)',
        caminho_heatmap_res_4x,
        indices_destaque=indices_4x
    )

    # nova aplicação de Canny deteriorado (limiares ruins que adicionam mais ruído e grupos de pixels desconectados)
    canny_piorado_baixo = 20
    canny_piorado_alto = 70
    imagem_canny_piorado = cv2.Canny(
        imagem_cinza,
        canny_piorado_baixo,
        canny_piorado_alto,
        apertureSize=canny_tamanho_abertura,
        L2gradient=canny_l2_gradiente
    )

    # contar pixels nos dois canny
    pixels_canny_inicial = int(np.sum(imagem_canny > 0))
    pixels_canny_piorado = int(np.sum(imagem_canny_piorado > 0))

    # imprimir comparação
    print('\nComparação de pixels de borda (Canny inicial vs. Canny deteriorado):')
    print(f'Pixels de borda - Canny inicial ({canny_limiar_baixo}, {canny_limiar_alto}): {pixels_canny_inicial}')
    print(f'Pixels de borda - Canny deteriorado ({canny_piorado_baixo}, {canny_piorado_alto}): {pixels_canny_piorado}')
    print(f'Diferença absoluta: {abs(pixels_canny_inicial - pixels_canny_piorado)} pixels')

    # calcular transformada hough de novo
    hough_piorado = calcular_transformada_hough(
        imagem_canny_piorado,
        resolucao_rho=resolucao_rho,
        resolucao_theta_graus=resolucao_theta_graus
    )

    # selecionar picos de novo
    picos_piorado = selecionar_picos_hough(
        hough_piorado['acumulador'],
        hough_piorado['valores_rho'],
        hough_piorado['valores_theta_graus'],
        num_picos=5,
        limiar_minimo=None
    )

    # imprimir dados
    imprimir_tabela_picos(picos_piorado, '\nPicos selecionados (N = 5) - Canny Deteriorado')

    # gerar heatmap de novo
    indices_piorado = [(p['indice_rho'], p['indice_theta']) for p in picos_piorado]
    gerar_heatmap_hough(
        hough_piorado['acumulador'],
        hough_piorado['valores_rho'],
        hough_piorado['valores_theta_graus'],
        'Matriz Acumuladora - Canny Deteriorado (N = 5)',
        caminho_heatmap_canny_piorado,
        indices_destaque=indices_piorado
    )

    # legendar e combinar
    canny_piorado_leg = legendar_imagem(imagem_canny_piorado, 'Canny Deteriorado', 64, 64, 255)
    img_retas_piorado = desenhar_retas_hough(imagem_original, picos_piorado, cor=(0, 255, 0), espessura=2)
    retas_piorado_leg = legendar_imagem(img_retas_piorado, 'Retas (Canny Deteriorado)', 64, 64, (0, 0, 0))

    combinado_piorado = h_concat([para_rgb(canny_piorado_leg), retas_piorado_leg])
    salvar_imagem_rgb(caminho_retas_canny_piorado, combinado_piorado, formato_salvamento)

    # pico mais alto da matriz acumuladora inicial e reta única
    pico_mais_alto = picos_top5[0]
    inclinacao_pico_mais_alto = calcular_inclinacao_reta_opencv(pico_mais_alto['theta_graus'])

    # imprimir medidas
    print('\nParâmetros do pico mais alto da matriz acumuladora inicial:')
    print(f"Índice na matriz acumuladora (idx_rho, idx_theta): ({pico_mais_alto['indice_rho']}, {pico_mais_alto['indice_theta']})")
    print(f"rho (normal): {pico_mais_alto['rho']:.2f} pixels")
    print(f"theta (normal): {pico_mais_alto['theta_graus']:.2f} graus ({pico_mais_alto['theta_rad']:.4f} rad)")
    print(f"Número de votos: {pico_mais_alto['votos']}")
    print(f"Inclinação estimada da reta: {inclinacao_pico_mais_alto:.2f} graus")

    # desenhar imagem final de reta única
    img_reta_unica = desenhar_retas_hough(imagem_original, [pico_mais_alto], cor=(0, 255, 0), espessura=2)
    reta_unica_leg = legendar_imagem(img_reta_unica, 'Reta Única', 64, 64, (0, 0, 0))
    salvar_imagem_rgb(caminho_reta_unica, reta_unica_leg, formato_salvamento)