"""
=============================================================
  PMC – PERCEPTRON MULTICAMADAS COM BACKPROPAGATION
=============================================================
  Topologia  : 3 entradas → 10 neurônios (escondida) → 1 saída
  Ativação   : Logística (sigmoide) em todas as camadas
  Algoritmo  : Backpropagation (treinamento online – amostra a amostra)
  Parâmetros : η = 0,1  |  ε = 10⁻⁶  |  máx. 10 000 épocas
  Threshold  : 0,5 para classificação binária (matriz de confusão)
=============================================================
  Dependências: numpy, matplotlib, pandas, openpyxl
  Instalação : pip install numpy matplotlib pandas openpyxl
=============================================================
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')   # backend sem janela — troque por 'TkAgg' ou remova se quiser janela
import matplotlib.pyplot as plt
import pandas as pd
from copy import deepcopy

# ──────────────────────────────────────────────────────────────
# 1. DADOS DE TREINAMENTO (Tabela 1)
# ──────────────────────────────────────────────────────────────
# Cada linha: [x1, x2, x3]  →  d (saída desejada)

X_TRAIN = np.array([
    [0.0611, 0.2860, 0.7464],
    [0.5102, 0.7464, 0.0860],
    [0.0004, 0.6916, 0.5006],
    [0.9430, 0.4476, 0.2648],
    [0.1399, 0.1610, 0.2477],
    [0.6423, 0.3229, 0.8567],
    [0.6492, 0.0007, 0.6422],
    [0.1818, 0.5078, 0.9046],
    [0.7382, 0.2647, 0.1916],
    [0.3879, 0.1307, 0.8656],
    [0.1903, 0.6523, 0.7820],
    [0.8401, 0.4490, 0.2719],
    [0.0029, 0.3264, 0.2476],
    [0.7088, 0.9342, 0.2763],
    [0.1283, 0.1882, 0.7253],
    [0.8882, 0.3077, 0.8931],
    [0.2225, 0.9182, 0.7820],
    [0.1957, 0.8423, 0.3085],
    [0.9991, 0.5914, 0.3933],
    [0.2299, 0.1524, 0.7353],
])

D_TRAIN = np.array([
    0.4831, 0.5965, 0.5318, 0.6843, 0.2872,
    0.7663, 0.5666, 0.6601, 0.5427, 0.5836,
    0.6950, 0.6790, 0.2956, 0.7742, 0.4662,
    0.8093, 0.7581, 0.5826, 0.7938, 0.5012,
])

# ──────────────────────────────────────────────────────────────
# 2. FUNÇÃO DE ATIVAÇÃO – SIGMOIDE LOGÍSTICA
# ──────────────────────────────────────────────────────────────

def sigmoid(x):
    """Função logística: f(x) = 1 / (1 + e^(-x))"""
    return 1.0 / (1.0 + np.exp(-np.clip(x, -500, 500)))  # clip evita overflow

def sigmoid_deriv(out):
    """Derivada da sigmoide em função da SAÍDA: f'(x) = f(x) · (1 − f(x))"""
    return out * (1.0 - out)


# ──────────────────────────────────────────────────────────────
# 3. CLASSE PMC – PERCEPTRON MULTICAMADAS
# ──────────────────────────────────────────────────────────────

class PMC:
    """
    Rede PMC com uma camada escondida.

    Atributos
    ---------
    n_in    : número de entradas  (3)
    n_hid   : neurônios escondidos (10)
    n_out   : neurônios de saída  (1)
    eta     : taxa de aprendizagem η
    W1, b1  : pesos e bias entrada→escondida  (n_hid × n_in)
    W2, b2  : pesos e bias escondida→saída   (n_out × n_hid)
    """

    def __init__(self, n_in=3, n_hid=10, n_out=1, eta=0.1, seed=None):
        rng = np.random.default_rng(seed)          # gerador com semente opcional

        # Pesos inicializados ALEATORIAMENTE entre 0 e 1
        self.W1 = rng.random((n_hid, n_in))        # 10 × 3
        self.b1 = rng.random((n_hid, 1))            # 10 × 1
        self.W2 = rng.random((n_out, n_hid))        # 1  × 10
        self.b2 = rng.random((n_out, 1))            # 1  × 1

        self.eta   = eta
        self.n_hid = n_hid

    # ----------------------------------------------------------
    # FORWARD PASS – propagação da entrada até a saída
    # ----------------------------------------------------------
    def forward(self, x):
        """
        Calcula a saída da rede para um vetor de entrada x (n_in,).

        Retorna
        -------
        y     : saída escalar da rede
        h_out : saídas da camada escondida (para uso no backward)
        """
        x_col = x.reshape(-1, 1)                    # (3, 1)

        # Camada escondida: net_j = W1·x + b1 → saída = f(net_j)
        h_net = self.W1 @ x_col + self.b1           # (10, 1)
        h_out = sigmoid(h_net)                       # (10, 1)

        # Camada de saída: net_k = W2·h_out + b2 → saída = f(net_k)
        o_net = self.W2 @ h_out + self.b2            # (1, 1)
        y     = sigmoid(o_net)                       # (1, 1)

        return float(y.flat[0]), h_out                # escalar + (10, 1)

    # ----------------------------------------------------------
    # BACKWARD PASS – retropropagação e atualização de pesos
    # ----------------------------------------------------------
    def backward(self, x, d, h_out, y):
        """
        Atualiza pesos pelo algoritmo Backpropagation (modo online).

        Parâmetros
        ----------
        x     : vetor de entrada (n_in,)
        d     : saída desejada (escalar)
        h_out : saídas da camada escondida (10, 1)
        y     : saída da rede (escalar)
        """
        x_col = x.reshape(-1, 1)                    # (3, 1)
        err   = d - y                               # erro escalar

        # Delta da camada de saída: δ_k = (d − y) · f'(y)
        delta_out = err * sigmoid_deriv(y)           # escalar

        # Delta de cada neurônio escondido:
        # δ_j = f'(h_j) · W2_kj · δ_k   (retropropagação)
        delta_hid = sigmoid_deriv(h_out) * (self.W2.T * delta_out)  # (10, 1)

        # Atualização dos pesos da camada de saída:
        # ΔW2 = η · δ_k · h_out^T
        self.W2 += self.eta * delta_out * h_out.T   # (1, 10)
        self.b2 += self.eta * delta_out             # (1, 1)

        # Atualização dos pesos da camada escondida:
        # ΔW1 = η · δ_j · x^T
        self.W1 += self.eta * delta_hid * x_col.T  # (10, 3)
        self.b1 += self.eta * delta_hid             # (10, 1)

    # ----------------------------------------------------------
    # TREINAR – loop de épocas com critério de parada
    # ----------------------------------------------------------
    def train(self, X, D, epsilon=1e-6, max_epochs=100_000, verbose=True):
        """
        Treina a rede pelo algoritmo Backpropagation (online).

        Parâmetros
        ----------
        X         : matriz de entradas (N × n_in)
        D         : vetor de saídas desejadas (N,)
        epsilon   : critério de parada (MSE < ε)
        max_epochs: número máximo de épocas
        verbose   : imprime progresso a cada 10 000 épocas

        Retorna
        -------
        history : lista de MSE por época
        epochs  : número de épocas realizadas
        """
        N = len(D)
        history = []                                 # histórico de MSE por época

        idx = np.arange(N)

        for epoch in range(1, max_epochs + 1):
            sum_err = 0.0

            # Percorre cada amostra (treinamento ONLINE — uma por vez)
            for i in idx:
                x_col = X[i].reshape(-1, 1)          # (3, 1)

                # ── Forward ──────────────────────────────────
                h_net = self.W1 @ x_col + self.b1    # (10, 1)
                h_out = sigmoid(h_net)                # (10, 1)
                o_net = self.W2 @ h_out + self.b2    # (1, 1)
                y     = float(sigmoid(o_net).flat[0])

                err      = D[i] - y
                sum_err += 0.5 * err * err

                # ── Backward ─────────────────────────────────
                # Delta saída
                d_out = err * y * (1.0 - y)
                # Delta neurônios escondidos
                d_hid = h_out * (1.0 - h_out) * (self.W2.T * d_out)

                # ── Atualização dos pesos ─────────────────────
                self.W2 += self.eta * d_out * h_out.T
                self.b2 += self.eta * d_out
                self.W1 += self.eta * d_hid * x_col.T
                self.b1 += self.eta * d_hid

            # MSE médio da época: E = (1/N) · Σ 0.5·(d − ŷ)²
            mse = sum_err / N
            history.append(mse)

            if verbose and epoch % 1_000 == 0:
                print(f"  Época {epoch:6d} | MSE = {mse:.2e}")

            # Critério de parada: MSE abaixo do limiar ε
            if mse <= epsilon:
                if verbose:
                    print(f"  Convergiu na época {epoch} | MSE = {mse:.2e}")
                break

        return history, epoch

    # ----------------------------------------------------------
    # PREDIZER – operação da rede após treinamento
    # ----------------------------------------------------------
    def predict(self, X):
        """
        Estima a saída para um conjunto de entradas X (N × n_in).
        Retorna vetor de predições (N,).
        """
        return np.array([self.forward(x)[0] for x in X])


# ──────────────────────────────────────────────────────────────
# 4. MÉTRICAS DE CLASSIFICAÇÃO
# ──────────────────────────────────────────────────────────────

def classification_metrics(d_true, y_pred, threshold=0.5):
    """
    Computa a matriz de confusão e métricas de classificação.

    Regra de decisão: positivo (1) se valor ≥ threshold, senão negativo (0).

    Retorna dicionário com: TP, TN, FP, FN,
    Nacertos, Nerros, Acuracia, Sensibilidade, Especificidade, Precisao.
    """
    real = (d_true  >= threshold).astype(int)   # rótulos reais
    pred = (y_pred  >= threshold).astype(int)   # rótulos preditos

    TP = int(np.sum((real == 1) & (pred == 1)))
    TN = int(np.sum((real == 0) & (pred == 0)))
    FP = int(np.sum((real == 0) & (pred == 1)))
    FN = int(np.sum((real == 1) & (pred == 0)))

    N        = TP + TN + FP + FN
    Nacertos = TP + TN
    Nerros   = FP + FN

    Acuracia       = Nacertos / N
    Sensibilidade  = TP / (TP + FN) if (TP + FN) > 0 else 0.0  # Recall
    Especificidade = TN / (TN + FP) if (TN + FP) > 0 else 0.0
    Precisao       = TP / (TP + FP) if (TP + FP) > 0 else 0.0

    return {
        "TP": TP, "TN": TN, "FP": FP, "FN": FN,
        "Nacertos": Nacertos, "Nerros": Nerros,
        "Acuracia": Acuracia,
        "Sensibilidade": Sensibilidade,
        "Especificidade": Especificidade,
        "Precisao": Precisao,
    }


def print_confusion_matrix(mt, title="Matriz de Confusão"):
    """Imprime a matriz de confusão formatada no terminal."""
    print(f"\n  ┌─ {title} ────────────────────┐")
    print(f"  │               Pred. Pos.   Pred. Neg. │")
    print(f"  │  Real Pos.   VP = {mt['TP']:3d}      FN = {mt['FN']:3d}    │")
    print(f"  │  Real Neg.   FP = {mt['FP']:3d}      VN = {mt['TN']:3d}    │")
    print(f"  └────────────────────────────────────────┘")
    print(f"  Nacertos = {mt['Nacertos']}  |  Nerros = {mt['Nerros']}")
    print(f"  Acurácia       = {mt['Acuracia']*100:.1f}%")
    print(f"  Sensibilidade  = {mt['Sensibilidade']*100:.1f}%")
    print(f"  Especificidade = {mt['Especificidade']*100:.1f}%")
    print(f"  Precisão       = {mt['Precisao']*100:.1f}%")


# ──────────────────────────────────────────────────────────────
# 5. PLOTAR EVOLUÇÃO DO ERRO (MSE × Épocas)
# ──────────────────────────────────────────────────────────────

def plot_errors(all_histories, all_epochs, title="Evolução do MSE por Treinamento"):
    """
    Plota o MSE em função das épocas para os 5 treinamentos.
    Usa escala logarítmica no eixo Y para melhor visualização.
    """
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    axes = axes.flatten()

    # Gráfico conjunto (primeiro painel)
    ax0 = axes[0]
    for i, (hist, ep) in enumerate(zip(all_histories, all_epochs)):
        ax0.semilogy(hist, color=colors[i], alpha=0.8,
                     label=f"T{i+1} ({ep} ép.)", linewidth=1.2)
    ax0.set_title("Todos os treinamentos", fontsize=11)
    ax0.set_xlabel("Épocas")
    ax0.set_ylabel("MSE (log)")
    ax0.legend(fontsize=9)
    ax0.grid(True, which='both', alpha=0.3)

    # Um gráfico por treinamento
    for i, (hist, ep) in enumerate(zip(all_histories, all_epochs)):
        ax = axes[i + 1]
        ax.semilogy(hist, color=colors[i], linewidth=1.2)
        ax.axhline(1e-6, color='gray', linestyle='--', alpha=0.6, label='ε = 10⁻⁶')
        ax.set_title(f"Treinamento {i+1}  ({ep} épocas)", fontsize=11)
        ax.set_xlabel("Épocas")
        ax.set_ylabel("MSE (log)")
        ax.legend(fontsize=9)
        ax.grid(True, which='both', alpha=0.3)

    plt.suptitle(title, fontsize=13, fontweight='bold', y=1.01)
    plt.tight_layout()
    plt.savefig("evolucao_mse.png", dpi=150, bbox_inches='tight')
    print("\n  Gráfico salvo em: evolucao_mse.png")
    plt.show()



# ──────────────────────────────────────────────────────────────
# 6. PLOTAR MATRIZES DE CONFUSÃO + MÉTRICAS (figura única)
# ──────────────────────────────────────────────────────────────

def plot_confusion_matrices(all_metrics, threshold=0.5):
    """
    Gera uma figura com 5 subplots (um por rede treinada).
    Cada subplot exibe:
      - A matriz de confusão 2x2 como heatmap colorido
      - VP/FN/FP/VN: acertos em verde, erros em vermelho
      - As 5 métricas listadas abaixo da matriz
    Positivo = d >= threshold  |  Negativo = d < threshold
    """
    color_acerto = '#27ae60'   # verde — VP e VN
    color_erro   = '#c0392b'   # vermelho — FP e FN
    text_white   = 'white'

    fig, axes = plt.subplots(1, 5, figsize=(18, 5))
    fig.suptitle(
        f"Matrizes de Confusão — 5 Redes Treinadas  (threshold = {threshold})",
        fontsize=14, fontweight='bold', y=1.02
    )

    for i, (ax, mt) in enumerate(zip(axes, all_metrics)):

        # Matriz: linha = Real, coluna = Predito
        # [TP  FN]
        # [FP  TN]
        matrix = [[mt['TP'], mt['FN']], [mt['FP'], mt['TN']]]
        labels = [['VP', 'FN'], ['FP', 'VN']]
        cores  = [[color_acerto, color_erro], [color_erro, color_acerto]]

        # Desenha cada célula como retângulo colorido
        for r in range(2):
            for c in range(2):
                # Retângulo de fundo colorido
                ax.add_patch(plt.Rectangle(
                    (c, 1 - r), 1, 1,
                    color=cores[r][c], alpha=0.88
                ))
                # Valor numérico no centro da célula
                ax.text(c + 0.5, 1 - r + 0.58, str(matrix[r][c]),
                        ha='center', va='center',
                        fontsize=24, fontweight='bold', color=text_white)
                # Rótulo (VP / FN / FP / VN) abaixo do número
                ax.text(c + 0.5, 1 - r + 0.28, labels[r][c],
                        ha='center', va='center',
                        fontsize=11, color=text_white)

        # Cabeçalhos das colunas
        ax.text(0.5, 2.18, 'Pred. Pos.', ha='center', va='center',
                fontsize=9, color='#333', fontweight='bold')
        ax.text(1.5, 2.18, 'Pred. Neg.', ha='center', va='center',
                fontsize=9, color='#333', fontweight='bold')

        # Cabeçalhos das linhas
        ax.text(-0.06, 1.5, 'Real\nPos.', ha='right', va='center',
                fontsize=9, color='#333', fontweight='bold')
        ax.text(-0.06, 0.5, 'Real\nNeg.', ha='right', va='center',
                fontsize=9, color='#333', fontweight='bold')

        # Linha divisória branca entre células
        ax.axhline(1, color='white', linewidth=2.5)
        ax.axvline(1, color='white', linewidth=2.5)

        # Bloco de métricas abaixo da matriz
        txt = (
            f"Nacertos={mt['Nacertos']}  Nerros={mt['Nerros']}\n"
            f"Acurácia       = {mt['Acuracia']*100:.1f}%\n"
            f"Sensibilidade  = {mt['Sensibilidade']*100:.1f}%\n"
            f"Especificidade = {mt['Especificidade']*100:.1f}%\n"
            f"Precisão       = {mt['Precisao']*100:.1f}%"
        )
        ax.text(1.0, -0.06, txt,
                ha='center', va='top', fontsize=8.5,
                bbox=dict(boxstyle='round,pad=0.4', facecolor='#f8f8f8',
                          edgecolor='#cccccc'))

        # Configurações do eixo
        ax.set_xlim(0, 2)
        ax.set_ylim(-1.05, 2.35)
        ax.set_aspect('equal')
        ax.axis('off')
        ax.set_title(f'Rede T{i+1}', fontsize=12, fontweight='bold', pad=6)

    plt.tight_layout()
    plt.savefig('matrizes_confusao.png', dpi=150, bbox_inches='tight')
    print("  Gráfico salvo em: matrizes_confusao.png")
    plt.show()

# ──────────────────────────────────────────────────────────────
# 7. CARREGAR DADOS DE VALIDAÇÃO (Excel ou CSV)
# ──────────────────────────────────────────────────────────────

def load_validation_data(filepath):
    """
    Carrega dados de validação de um arquivo Excel (.xlsx) ou CSV.
    Espera colunas: Amostra, x1, x2, x3, d  (cabeçalho na linha 1).

    Retorna X_val (N×3), D_val (N,).
    """
    if filepath.endswith(".csv"):
        df = pd.read_csv(filepath)
    else:
        df = pd.read_excel(filepath)

    # Tenta localizar as colunas (case-insensitive)
    df.columns = [c.strip().lower() for c in df.columns]
    X_val = df[['x1', 'x2', 'x3']].values.astype(float)
    D_val = df['d'].values.astype(float)
    return X_val, D_val


# ──────────────────────────────────────────────────────────────
# 8. PROGRAMA PRINCIPAL
# ──────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("  PMC – BACKPROPAGATION  |  3 → 10 → 1  |  Sigmoide")
    print("  η = 0.1  |  ε = 10⁻⁶  |  5 Treinamentos independentes")
    print("=" * 60)

    # Parâmetros
    ETA       = 0.1
    EPSILON   = 1e-6
    MAX_EP    = 10_000
    N_TRAINS  = 5
    THRESHOLD = 0.5       # limiar para classificação binária

    # ── 7.1  CARREGA DADOS DE VALIDAÇÃO ─────────────────────
    # Por padrão usa os próprios dados de treino para validação.
    # Para usar um arquivo externo, descomente a linha abaixo:
    #   X_val, D_val = load_validation_data("validacao.xlsx")
    X_val, D_val = X_TRAIN.copy(), D_TRAIN.copy()

    # ── 7.2  EXECUTA 5 TREINAMENTOS ─────────────────────────
    all_histories = []
    all_epochs    = []
    all_models    = []
    all_metrics   = []

    print("\n  Tabela 1 – Resultados dos treinamentos\n")
    print(f"  {'Trein.':<8} {'Épocas':>10} {'MSE Final':>14}")
    print("  " + "-" * 36)

    for t in range(N_TRAINS):
        print(f"\n  ── Treinamento {t+1} ──────────────────────")

        # Cria e treina a rede (pesos aleatórios novos a cada rodada)
        net = PMC(n_in=3, n_hid=10, n_out=1, eta=ETA)
        history, epochs = net.train(X_TRAIN, D_TRAIN,
                                    epsilon=EPSILON,
                                    max_epochs=MAX_EP,
                                    verbose=True)

        all_histories.append(history)
        all_epochs.append(epochs)
        all_models.append(deepcopy(net))

        print(f"  {'T'+str(t+1):<8} {epochs:>10,} {history[-1]:>14.2e}")

    # ── 7.3  VALIDAÇÃO DAS REDES ────────────────────────────
    print("\n\n" + "=" * 60)
    print("  VALIDAÇÃO – Tabela 2")
    print("=" * 60)

    # Monta DataFrame de saída para as 5 redes
    rows = []
    for i in range(len(D_val)):
        row = {"Amostra": i+1,
               "x1": X_val[i,0], "x2": X_val[i,1], "x3": X_val[i,2],
               "d": D_val[i]}
        for t, net in enumerate(all_models):
            y_hat = net.predict(X_val[i:i+1])[0]
            row[f"y(T{t+1})"] = round(y_hat, 4)
        rows.append(row)

    df_val = pd.DataFrame(rows)
    print("\n" + df_val.to_string(index=False))

    # Salva em Excel
    df_val.to_excel("tabela2_validacao.xlsx", index=False)
    print("\n  Arquivo salvo: tabela2_validacao.xlsx")

    # ── 7.4  MÉTRICAS E MATRIZ DE CONFUSÃO ──────────────────
    print("\n\n" + "=" * 60)
    print("  MÉTRICAS DE CLASSIFICAÇÃO (threshold = 0.5)")
    print("=" * 60)

    resumo = []
    for t, net in enumerate(all_models):
        y_pred = net.predict(X_val)
        mt = classification_metrics(D_val, y_pred, threshold=THRESHOLD)
        all_metrics.append(mt)

        print(f"\n  ── Rede T{t+1} ──────────────────────────────")
        print_confusion_matrix(mt, title=f"Rede T{t+1}")
        resumo.append({
            "Rede": f"T{t+1}",
            "Épocas": all_epochs[t],
            "MSE Final": f"{all_histories[t][-1]:.2e}",
            "Nacertos": mt['Nacertos'],
            "Nerros": mt['Nerros'],
            "Acurácia (%)": f"{mt['Acuracia']*100:.1f}",
            "Sensibilidade (%)": f"{mt['Sensibilidade']*100:.1f}",
            "Especificidade (%)": f"{mt['Especificidade']*100:.1f}",
            "Precisão (%)": f"{mt['Precisao']*100:.1f}",
        })

    # Tabela resumo das métricas
    df_resumo = pd.DataFrame(resumo)
    print("\n\n  RESUMO FINAL\n")
    print(df_resumo.to_string(index=False))
    df_resumo.to_excel("tabela_metricas.xlsx", index=False)
    print("\n  Arquivo salvo: tabela_metricas.xlsx")

    # ── 7.5  GRÁFICOS ───────────────────────────────────────
    print("\n  Gerando gráficos de evolução do MSE...")
    plot_errors(all_histories, all_epochs)

    print("  Gerando matrizes de confusão...")
    plot_confusion_matrices(all_metrics)

    print("\n  Concluído.")


# ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    main()
