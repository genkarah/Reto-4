import pandas as pd
import matplotlib.pyplot as plt


def load_transactions(path):
    transactions = []
    archivo = open(path, "r", encoding="utf-8")
    for linea in archivo:
        linea = linea.strip()
        if linea == "":
            continue
        ticket = set()
        partes = linea.split(",")
        for item in partes:
            item = item.strip()
            if item != "":
                ticket.add(item)
        if len(ticket) > 0:
            transactions.append(ticket)
    archivo.close()
    return transactions


def support(transactions, itemset):
    if len(transactions) == 0:
        raise ValueError("La lista de transacciones esta vacia")
    itemset = set(itemset)
    contador = 0
    for t in transactions:
        if itemset.issubset(t):
            contador = contador + 1
    return contador / len(transactions)


def apriori(transactions, min_support=0.05, max_len=None, verbose=False):
    if min_support <= 0 or min_support > 1:
        raise ValueError("min_support debe ser mayor que 0 y menor o igual a 1")
    if len(transactions) == 0:
        raise ValueError("La lista de transacciones esta vacia")

    n = len(transactions)
    resultados = []

    # nivel 1
    conteos = {}
    for t in transactions:
        for item in t:
            if item in conteos:
                conteos[item] = conteos[item] + 1
            else:
                conteos[item] = 1

    frecuentes = []
    for item in conteos:
        sop = conteos[item] / n
        if sop >= min_support:
            frecuentes.append(frozenset([item]))
            resultados.append([frozenset([item]), sop])

    if verbose:
        print("k=1:", len(conteos), "candidatos,", len(frecuentes), "frecuentes")

    k = 2
    while len(frecuentes) > 0:
        if max_len is not None and k > max_len:
            break

        # unir itemsets de tamaño k-1 para formar candidatos de tamaño k
        candidatos = []
        for i in range(len(frecuentes)):
            for j in range(i + 1, len(frecuentes)):
                union = frecuentes[i] | frecuentes[j]
                if len(union) == k and union not in candidatos:
                    candidatos.append(union)

        # poda: todos los subconjuntos de tamaño k-1 deben ser frecuentes
        set_frecuentes = set(frecuentes)
        candidatos_podados = []
        for c in candidatos:
            es_bueno = True
            for item in c:
                sub = c - frozenset([item])
                if sub not in set_frecuentes:
                    es_bueno = False
                    break
            if es_bueno:
                candidatos_podados.append(c)

        # contar soporte solo de los que sobrevivieron
        nuevos_frecuentes = []
        for c in candidatos_podados:
            sop = support(transactions, c)
            if sop >= min_support:
                nuevos_frecuentes.append(c)
                resultados.append([c, sop])

        if verbose:
            print("k=" + str(k) + ":", len(candidatos_podados), "candidatos,", len(nuevos_frecuentes), "frecuentes")

        frecuentes = nuevos_frecuentes
        k = k + 1

    df = pd.DataFrame(resultados, columns=["itemsets", "support"])
    df = df.sort_values(by="support", ascending=False)
    df = df.reset_index(drop=True)
    return df


def plot_itemsets(frequent_itemsets, top_n=10):
    top = frequent_itemsets.sort_values(by="support", ascending=False).head(top_n)
    etiquetas = []
    for itemset in top["itemsets"]:
        etiquetas.append(", ".join(sorted(itemset)))
    valores = list(top["support"])

    etiquetas.reverse()
    valores.reverse()

    plt.figure(figsize=(10, 6))
    plt.barh(etiquetas, valores, color="steelblue")
    plt.xlabel("Soporte")
    plt.ylabel("Itemset")
    plt.title("Top " + str(top_n) + " itemsets frecuentes")
    plt.tight_layout()
    plt.show()
    return None


def association_rules(frequent_itemsets, min_confidence=0.5):
    if min_confidence <= 0 or min_confidence > 1:
        raise ValueError("min_confidence debe ser mayor que 0 y menor o igual a 1")

    soportes = {}
    for i in range(len(frequent_itemsets)):
        soportes[frequent_itemsets["itemsets"][i]] = frequent_itemsets["support"][i]

    reglas = []
    for itemset in soportes:
        if len(itemset) < 2:
            continue
        items = list(itemset)
        # todas las formas de partir el itemset en antecedente y consecuente
        for num in range(1, 2 ** len(items) - 1):
            antecedente = set()
            for pos in range(len(items)):
                if (num >> pos) & 1 == 1:
                    antecedente.add(items[pos])
            antecedente = frozenset(antecedente)
            consecuente = itemset - antecedente
            sop_regla = soportes[itemset]
            confianza = sop_regla / soportes[antecedente]
            lift = confianza / soportes[consecuente]
            if confianza >= min_confidence:
                reglas.append([antecedente, consecuente, sop_regla, confianza, lift])

    df = pd.DataFrame(reglas, columns=["antecedents", "consequents", "support", "confidence", "lift"])
    df = df.sort_values(by="confidence", ascending=False)
    df = df.reset_index(drop=True)
    return df


def plot_rules(rules):
    plt.figure(figsize=(8, 6))
    plt.scatter(rules["support"], rules["confidence"], c=rules["lift"], cmap="viridis")
    plt.colorbar(label="Lift")
    plt.xlabel("Soporte")
    plt.ylabel("Confianza")
    plt.title("Reglas de asociacion")
    plt.tight_layout()
    plt.show()
    return None


if __name__ == "__main__":
    transactions = load_transactions("groceries.csv")
    print("Numero de transacciones:", len(transactions))

    # min_support = 0.02 porque con 0.05 casi no salen pares de productos
    # y con 0.01 salen demasiados itemsets
    frecuentes = apriori(transactions, min_support=0.02, verbose=True)
    print(frecuentes.head(20))

    plot_itemsets(frecuentes, top_n=10)

    reglas = association_rules(frecuentes, min_confidence=0.3)
    print(reglas)
    plot_rules(reglas)
