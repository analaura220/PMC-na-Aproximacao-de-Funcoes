"""
=============================================================
  PMC – PERCEPTRON MULTICAMADAS COM BACKPROPAGATION
=============================================================
  Topologia  : 3 entradas → 10 neurônios (escondida) → 1 saída
  Ativação   : Logística (sigmoide) em todas as camadas
  Algoritmo  : Backpropagation (treinamento online – amostra a amostra)
  Critério   : Parada por diferença de MSE entre épocas (Δ MSE < δ)
  Parâmetros : η = 0.1  |  α = 0.9  |  δ = 10⁻⁶  |  máx. 10 000 épocas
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
    return 1.0 / (1.0 + np.exp(-np.clip(x, -500, 500)))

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

    def __init__(self, n_in=3, n_hid=10, n_out=1, eta=0.1, alpha=0.9, seed=None):
        rng = np.random.default_rng(seed)

        # Pesos inicializados ALEATORIAMENTE em [-0.5, 0.5] (simétrico em torno de 0)
        self.W1 = rng.uniform(-0.5, 0.5, (n_hid, n_in)) # 10 × 3
        self.b1 = rng.uniform(-0.5, 0.5, (n_hid, 1))    # 10 × 1
        self.W2 = rng.uniform(-0.5, 0.5, (n_out, n_hid)) # 1  × 10
        self.b2 = rng.uniform(-0.5, 0.5, (n_out, 1))     # 1  × 1

        # Variações anteriores de pesos/bias para o termo de momento
        self.dW1_prev = np.zeros_like(self.W1)
        self.db1_prev = np.zeros_like(self.b1)
        self.dW2_prev = np.zeros_like(self.W2)
        self.db2_prev = np.zeros_like(self.b2)

        self.eta   = eta
        self.alpha = alpha
        self.n_hid = n_hid

    # ----------------------------------------------------------
    # FORWARD PASS
    # ----------------------------------------------------------
    def forward(self, x):
        """Calcula a saída da rede para um vetor de entrada x (n_in,)."""
        x_col = x.reshape(-1, 1)

        h_net = self.W1 @ x_col + self.b1
        h_out = sigmoid(h_net)

        o_net = self.W2 @ h_out + self.b2
        y     = sigmoid(o_net)

        return float(y.flat[0]), h_out

    # ----------------------------------------------------------
    # BACKWARD PASS
    # ----------------------------------------------------------
    def backward(self, x, d, h_out, y):
        """Atualiza pesos pelo algoritmo Backpropagation (modo online)."""
        x_col = x.reshape(-1, 1)
        err   = d - y

        delta_out = err * sigmoid_deriv(y)
        delta_hid = sigmoid_deriv(h_out) * (self.W2.T * delta_out)

        dW2 = self.eta * delta_out * h_out.T + self.alpha * self.dW2_prev
        db2 = self.eta * delta_out          + self.alpha * self.db2_prev
        dW1 = self.eta * delta_hid * x_col.T + self.alpha * self.dW1_prev
        db1 = self.eta * delta_hid          + self.alpha * self.db1_prev

        self.W2 += dW2; self.b2 += db2
        self.W1 += dW1; self.b1 += db1

        self.dW2_prev, self.db2_prev = dW2, db2
        self.dW1_prev, self.db1_prev = dW1, db1

    # ----------------------------------------------------------
    # TREINAR – com critério de parada por diferença entre épocas
    # ----------------------------------------------------------
    def train(self, X, D, delta=1e-6, max_epochs=100_000, verbose=True):
        """
        Treina a rede pelo algoritmo Backpropagation (online).

        Parâmetros
        ----------
        X         : matriz de entradas (N × n_in)
        D         : vetor de saídas desejadas (N,)
        delta     : critério de parada (|MSE_t - MSE_{t-1}| < δ)
        max_epochs: número máximo de épocas
        verbose   : imprime progresso a cada 1 000 épocas

        Retorna
        -------
        history : lista de MSE por época
        epochs  : número de épocas realizadas
        """
        N = len(D)
        history = []

        idx = np.arange(N)
        previous_mse = float('inf')

        for epoch in range(1, max_epochs + 1):
            sum_err = 0.0

            for i in idx:
                x_col = X[i].reshape(-1, 1)

                # Forward
                h_net = self.W1 @ x_col + self.b1
                h_out = sigmoid(h_net)
                o_net = self.W2 @ h_out + self.b2
                y     = float(sigmoid(o_net).flat[0])

                err      = D[i] - y
                sum_err += 0.5 * err * err

                # Backward com momento: ΔW(t) = η·δ·x + α·ΔW(t-1)
                d_out = err * y * (1.0 - y)
                d_hid = h_out * (1.0 - h_out) * (self.W2.T * d_out)

                dW2 = self.eta * d_out * h_out.T + self.alpha * self.dW2_prev
                db2 = self.eta * d_out          + self.alpha * self.db2_prev
                dW1 = self.eta * d_hid * x_col.T + self.alpha * self.dW1_prev
                db1 = self.eta * d_hid          + self.alpha * self.db1_prev

                self.W2 += dW2; self.b2 += db2
                self.W1 += dW1; self.b1 += db1

                self.dW2_prev, self.db2_prev = dW2, db2
                self.dW1_prev, self.db1_prev = dW1, db1

            # MSE médio da época
            mse = sum_err / N
            history.append(mse)

            if verbose and epoch % 1_000 == 0:
                if epoch == 1:
                    delta_mse = mse
                else:
                    delta_mse = abs(previous_mse - mse)
                print(f"  Época {epoch:6d} | MSE = {mse:.2e} | ΔMse = {delta_mse:.2e}")

            # ─── CRITÉRIO DE PARADA: diferença entre épocas ───
            if epoch > 1:
                delta_mse = abs(previous_mse - mse)
                
                if delta_mse < delta:
                    if verbose:
                        print(f"  ✓ Convergência detectada na época {epoch}")
                        print(f"    MSE = {mse:.2e} | ΔMse = {delta_mse:.2e} < {delta:.2e}")
                    break

            previous_mse = mse

        return history, epoch

    # ----------------------------------------------------------
    # PREDIZER
    # ----------------------------------------------------------
    def predict(self, X):
        """Estima a saída para um conjunto de entradas X (N × n_in)."""
        return np.array([self.forward(x)[0] for x in X])


# ──────────────────────────────────────────────────────────────
# 4. COMPARAR ERRO ENTRE ÉPOCAS
# ──────────────────────────────────────────────────────────────

def compare_epoch_errors(history, epochs_to_check=[10, 50, 100, 500, 1000, 5000]):
    """
    Compara o erro quadrado (MSE) de uma época com a anterior.
    Mostra a redução de erro entre épocas específicas.
    """
    print("\n" + "─" * 100)
    print("  COMPARAÇÃO DE ERRO ENTRE ÉPOCAS (Δ MSE)")
    print("─" * 100)
    print(f"  {'Época':>12} {'MSE':>20} {'Δ MSE (redução)':>25} {'% redução':>20}")
    print("  " + "-" * 100)
    
    for epoch in epochs_to_check:
        if epoch > len(history):
            continue
        
        current_mse = history[epoch - 1]
        
        if epoch == 1:
            print(f"  {epoch:>12} {current_mse:>20.2e} {'—':>25} {'—':>20}")
        else:
            previous_mse = history[epoch - 2]
            delta_mse = previous_mse - current_mse
            reduction_pct = (delta_mse / previous_mse) * 100 if previous_mse > 0 else 0
            
            print(f"  {epoch:>12} {current_mse:>20.2e} {delta_mse:>25.2e} {reduction_pct:>19.2f}%")
    
    print("  " + "-" * 100)
    print(f"  MSE Final (época {len(history)}): {history[-1]:.2e}\n")


# ──────────────────────────────────────────────────────────────
# 5. PLOTAR EVOLUÇÃO DO ERRO
# ──────────────────────────────────────────────────────────────

def plot_errors(all_histories, all_epochs, title="Evolução do MSE por Treinamento"):
    """Plota o MSE em função das épocas para os 5 treinamentos."""
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    axes = axes.flatten()

    # Gráfico conjunto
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
        ax.set_title(f"Treinamento {i+1}  ({ep} épocas)", fontsize=11)
        ax.set_xlabel("Épocas")
        ax.set_ylabel("MSE (log)")
        ax.grid(True, which='both', alpha=0.3)

    plt.suptitle(title, fontsize=13, fontweight='bold', y=1.01)
    plt.tight_layout()
    plt.savefig("evolucao_mse.png", dpi=150, bbox_inches='tight')
    print("  Gráfico salvo em: evolucao_mse.png")
    plt.show()


# ──────────────────────────────────────────────────────────────
# 6. PLOTAR COMPARAÇÃO: ESPERADO vs PREDITO
# ──────────────────────────────────────────────────────────────

def plot_predictions_vs_expected(all_models, all_epochs, X_val, D_val):
    """Gera um painel 1×5 com gráficos de comparação esperado vs predito."""
    fig, axes = plt.subplots(1, 5, figsize=(18, 5))
    fig.suptitle("Comparação: Valores Esperados vs Preditos (5 Redes Treinadas)",
                 fontsize=14, fontweight='bold', y=1.00)

    n_samples = len(D_val)
    x_pos = np.arange(1, n_samples + 1)

    for i, (ax, net) in enumerate(zip(axes, all_models)):
        y_pred = net.predict(X_val)
        errors = np.abs(D_val - y_pred)

        ax.plot(x_pos, D_val, 'b-', linewidth=2, label='Esperado', marker='o', 
                markersize=4, alpha=0.8)
        ax.scatter(x_pos, y_pred, color='red', s=60, label='Predito', 
                  marker='x', linewidth=2, zorder=5)

        for j in range(n_samples):
            ax.plot([x_pos[j], x_pos[j]], [D_val[j], y_pred[j]], 
                   'gray', alpha=0.4, linewidth=1)

        ax.set_xlabel("Amostra", fontsize=10)
        ax.set_ylabel("Saída", fontsize=10)
        ax.set_title(f"Rede T{i+1} ({all_epochs[i]} épocas)", fontsize=11, fontweight='bold')
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=9, loc='best')
        ax.set_ylim([0, 1])
        ax.set_xticks(x_pos)

    plt.tight_layout()
    plt.savefig("comparacao_esperado_vs_predito.png", dpi=150, bbox_inches='tight')
    print("  Gráfico salvo em: comparacao_esperado_vs_predito.png")
    plt.show()


# ──────────────────────────────────────────────────────────────
# 7. CARREGAR DADOS DE VALIDAÇÃO
# ──────────────────────────────────────────────────────────────

def load_validation_data(filepath):
    """Carrega dados de validação de um arquivo Excel (.xlsx) ou CSV."""
    if filepath.endswith(".csv"):
        df = pd.read_csv(filepath)
    else:
        df = pd.read_excel(filepath)

    df.columns = [c.strip().lower() for c in df.columns]
    X_val = df[['x1', 'x2', 'x3']].values.astype(float)
    D_val = df['d'].values.astype(float)
    return X_val, D_val


# ──────────────────────────────────────────────────────────────
# 8. PROGRAMA PRINCIPAL
# ──────────────────────────────────────────────────────────────

def main():
    print("=" * 80)
    print("  PMC – BACKPROPAGATION |  3 → 10 → 1  |  Sigmoide")
    print("  η = 0.1  |  α = 0.9  |  Critério de parada: Δ MSE < 10⁻⁶")
    print("  Pesos inicializados: [-0.5, 0.5]")
    print("=" * 80)

    # Parâmetros
    ETA       = 0.1
    DELTA     = 1e-6   # Diferença mínima entre épocas para continuar treinamento
    MAX_EP    = 100_000
    N_TRAINS  = 5

    # Carrega dados de validação
    X_val, D_val = X_TRAIN.copy(), D_TRAIN.copy()

    # Executa 5 treinamentos
    all_histories = []
    all_epochs    = []
    all_models    = []

    print("\n  Tabela 1 – Resultados dos treinamentos\n")
    print(f"  {'Trein.':<10} {'Épocas':>12} {'MSE Final':>16} {'Δ MSE Final':>18}")
    print("  " + "-" * 60)

    for t in range(N_TRAINS):
        print(f"\n  ── Treinamento {t+1} ──────────────────────────")

        net = PMC(n_in=3, n_hid=10, n_out=1, eta=ETA)
        history, epochs = net.train(X_TRAIN, D_TRAIN,
                                    delta=DELTA,
                                    max_epochs=MAX_EP,
                                    verbose=True)

        all_histories.append(history)
        all_epochs.append(epochs)
        all_models.append(deepcopy(net))

        # Delta MSE final
        final_delta = abs(history[-2] - history[-1]) if len(history) > 1 else history[-1]
        print(f"  {'T'+str(t+1):<10} {epochs:>12,} {history[-1]:>16.2e} {final_delta:>18.2e}")
        
        # Comparação de erros entre épocas
        compare_epoch_errors(history)

    # Validação das redes
    print("\n\n" + "=" * 80)
    print("  VALIDAÇÃO – Tabela 2")
    print("=" * 80)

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

    df_val.to_excel("tabela2_validacao.xlsx", index=False)
    print("\n  Arquivo salvo: tabela2_validacao.xlsx")

    # Resumo de desempenho
    print("\n\n" + "=" * 80)
    print("  RESUMO DE DESEMPENHO")
    print("=" * 80)

    resumo = []
    for t, net in enumerate(all_models):
        y_pred = net.predict(X_val)
        mse_val = np.mean((D_val - y_pred) ** 2)
        mae_val = np.mean(np.abs(D_val - y_pred))
        
        resumo.append({
            "Rede": f"T{t+1}",
            "Épocas": all_epochs[t],
            "MSE Final": f"{all_histories[t][-1]:.2e}",
            "MSE Validação": f"{mse_val:.2e}",
            "MAE Validação": f"{mae_val:.4f}",
        })

    df_resumo = pd.DataFrame(resumo)
    print("\n")
    print(df_resumo.to_string(index=False))
    df_resumo.to_excel("tabela_desempenho.xlsx", index=False)
    print("\n  Arquivo salvo: tabela_desempenho.xlsx")

    # Gráficos
    print("\n  Gerando gráficos de evolução do MSE...")
    plot_errors(all_histories, all_epochs)

    print("  Gerando gráficos de comparação esperado vs predito...")
    plot_predictions_vs_expected(all_models, all_epochs, X_val, D_val)

    print("\n  Concluído.")


# ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    main()