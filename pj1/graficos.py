import csv
import sys
import matplotlib.pyplot as plt
import numpy as np


def carregar_dados_csv(caminho_csv):

    colunas = [
        'n_quadro', 't_quadro', 'cent_u', 'cent_v', 'theta',
        'cent_x', 'cent_y', 'phi', 'extensao', 'solidez',
        'area', 't_exec', 't_total'
    ]
    dados = {col: [] for col in colunas}

    with open(caminho_csv, mode='r', newline='', encoding='utf-8') as arquivo:
        leitor = csv.DictReader(arquivo)
        if leitor.fieldnames is None:
            raise ValueError('O arquivo CSV está vazio ou não possui cabeçalho.')

        for linha in leitor:
            # Ignora linhas vazias ou registros sem detecção válida, se houver
            if not linha.get('n_quadro') or linha['n_quadro'].strip() == '':
                continue

            for col in colunas:
                valor_str = linha.get(col, '').strip()
                if valor_str == '' or valor_str.lower() == 'nan':
                    dados[col].append(np.nan)
                else:
                    dados[col].append(float(valor_str))

    return {col: np.asarray(valores, dtype=np.float64) for col, valores in dados.items()}


def formatar_eixo_tempo_quadros(ax, n_quadro, t_quadro):

    ax.set_xlabel('Quadro / Tempo')
    ax.grid(True, linestyle='--', alpha=0.5)

    if len(n_quadro) == 0:
        return

    ax.set_xlim(n_quadro[0], n_quadro[-1])

    num_ticks = min(8, len(n_quadro))
    indices = np.linspace(0, len(n_quadro) - 1, num_ticks, dtype=int)
    indices = np.unique(indices)

    rotulos = [
        f'{int(round(n_quadro[i]))}\n({t_quadro[i]:.2f} s)'
        for i in indices
    ]
    ax.set_xticks(n_quadro[indices])
    ax.set_xticklabels(rotulos)


def salvar_figura_jpeg(fig, caminho_saida):

    plt.tight_layout()
    fig.savefig(
        caminho_saida,
        format='jpg',
        dpi=150,
        bbox_inches='tight',
        pad_inches=0.15,
        pil_kwargs={'quality': 98}
    )
    plt.close(fig)


def plotar_serie_temporal(n_quadro, t_quadro, y, titulo, rotulo_y, caminho_saida):

    fig, ax = plt.subplots(figsize=(10, 5.5), dpi=150, facecolor='white')
    ax.set_facecolor('white')

    ax.plot(n_quadro, y, color='royalblue', linewidth=1.8, label=rotulo_y)
    formatar_eixo_tempo_quadros(ax, n_quadro, t_quadro)
    ax.set_ylim(bottom=0)
    ax.set_ylabel(rotulo_y)
    ax.set_title(titulo, fontweight='bold')
    ax.legend(loc='best', facecolor='white', edgecolor='black')

    salvar_figura_jpeg(fig, caminho_saida)


def plotar_trajetoria(u_ou_x, v_ou_y, angulo, num_setas, titulo, rotulo_eixo_1, rotulo_eixo_2, caminho_saida):

    fig, ax = plt.subplots(figsize=(9, 7), dpi=150, facecolor='white')
    ax.set_facecolor('white')

    mascara = (
        np.isfinite(u_ou_x)
        & np.isfinite(v_ou_y)
        & np.isfinite(angulo)
    )
    x_val = u_ou_x[mascara]
    y_val = v_ou_y[mascara]
    ang_val = angulo[mascara]

    if len(x_val) > 0:
        ax.plot(x_val, y_val, color='royalblue', linewidth=1.8, label='Trajetória')
        ax.scatter([x_val[0]], [y_val[0]], color='green', s=60, zorder=5, label='Início')
        ax.scatter([x_val[-1]], [y_val[-1]], color='red', s=60, zorder=5, label='Fim')

        n_amostras = min(max(1, int(num_setas)), len(x_val))
        idx_setas = np.unique(np.linspace(0, len(x_val) - 1, n_amostras, dtype=int))

        dx = np.cos(ang_val[idx_setas])
        dy = np.sin(ang_val[idx_setas])

        ax.quiver(
            x_val[idx_setas],
            y_val[idx_setas],
            dx,
            dy,
            angles='xy',
            scale_units='xy',
            color='crimson',
            width=0.004,
            zorder=6,
            label='Orientação'
        )

    ax.set_xlabel(rotulo_eixo_1)
    ax.set_ylabel(rotulo_eixo_2)
    ax.set_title(titulo, fontweight='bold')
    ax.set_aspect('equal', adjustable='datalim')
    ax.grid(True, linestyle='--', alpha=0.5)
    ax.legend(loc='best', facecolor='white', edgecolor='black')

    salvar_figura_jpeg(fig, caminho_saida)


def plotar_tempos_frame(n_quadro, t_quadro, t_exec, t_total, titulo, caminho_saida):

    fig, ax = plt.subplots(figsize=(10, 5.5), dpi=150, facecolor='white')
    ax.set_facecolor('white')

    ax.plot(n_quadro, t_exec, color='darkorange', linewidth=1.8, label='t_exec')
    ax.plot(n_quadro, t_total, color='seagreen', linewidth=1.8, label='t_total')

    formatar_eixo_tempo_quadros(ax, n_quadro, t_quadro)
    ax.set_ylim(bottom=0)
    ax.set_ylabel('Tempo por quadro (s)')
    ax.set_title(titulo, fontweight='bold')
    ax.grid(True, linestyle='--', alpha=0.5)
    ax.legend(loc='best', facecolor='white', edgecolor='black')

    salvar_figura_jpeg(fig, caminho_saida)


def main():

    if len(sys.argv) < 2:
        print('Uso: python gerar_graficos.py <arquivo.csv> [num_setas]')
        sys.exit(1)

    caminho_csv = sys.argv[1]
    prefixo, _ = caminho_csv.rsplit(".", 1)

    num_setas = 15
    if len(sys.argv) >= 3:
        num_setas = int(sys.argv[2])

    dados = carregar_dados_csv(caminho_csv)

    n_quadro = dados['n_quadro']
    t_quadro = dados['t_quadro']

    plotar_serie_temporal(
        n_quadro,
        t_quadro,
        dados['theta'],
        'Orientação no Plano da Imagem ao Longo do Tempo',
        'theta (rad)',
        f'graficos\\{prefixo}_orientacao_imagem__.jpg'
    )

    plotar_serie_temporal(
        n_quadro,
        t_quadro,
        dados['phi'],
        'Orientação no Plano do Mundo ao Longo do Tempo',
        'phi (rad)',
        f'graficos\\{prefixo}_orientacao_mundo__.jpg'
    )

    plotar_trajetoria(
        dados['cent_u'],
        dados['cent_v'],
        dados['theta'],
        num_setas,
        'Trajetória no Plano da Imagem',
        'Centroide u (px)',
        'Centroide v (px)',
        f'graficos\\{prefixo}_trajetoria_imagem__.jpg'
    )

    plotar_trajetoria(
        dados['cent_x'],
        dados['cent_y'],
        dados['phi'],
        num_setas,
        'Trajetória no Plano do Mundo',
        'Centroide Xw (mm)',
        'Centroide Yw (mm)',
        f'graficos\\{prefixo}_trajetoria_mundo__.jpg'
    )

    plotar_serie_temporal(
        n_quadro,
        t_quadro,
        dados['extensao'],
        'Extensão ao Longo do Tempo',
        'extensao',
        f'graficos\\{prefixo}_extensao__.jpg'
    )

    plotar_serie_temporal(
        n_quadro,
        t_quadro,
        dados['solidez'],
        'Solidez ao Longo do Tempo',
        'solidez',
        f'graficos\\{prefixo}_solidez__.jpg'
    )

    plotar_serie_temporal(
        n_quadro,
        t_quadro,
        dados['area'],
        'Área ao Longo do Tempo',
        'area (px)',
        f'graficos\\{prefixo}_area__.jpg'
    )

    plotar_tempos_frame(
        n_quadro,
        t_quadro,
        dados['t_exec'],
        dados['t_total'],
        'Tempo por Quadro ao Longo do Tempo',
        f'graficos\\{prefixo}_tempo_quadro__.jpg'
    )


if __name__ == '__main__':
    main()