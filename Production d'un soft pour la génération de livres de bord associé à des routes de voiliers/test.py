import matplotlib.pyplot as plt

x = [1, 2, 3]
y = [4, 5, 6]

fig, ax = plt.subplots()
sc = ax.scatter(x, y)

# Création d'une seule annotation réutilisable
annot = ax.annotate("314", xy=(0, 0), xytext=(10, 10), textcoords="offset points",
                    bbox=dict(boxstyle="round", fc="w"),
                    arrowprops=dict(arrowstyle="->"))
annot.set_visible(False)

# Fonction de mise à jour de l'annotation
def update_annot(ind):
    pos = sc.get_offsets()[ind]
    annot.xy = pos
    annot.set_text("314")

# Fonction de gestion du survol
def on_move(event):
    if event.inaxes == ax:
        cont, ind = sc.contains(event)
        if cont:
            update_annot(ind["ind"][0])
            annot.set_visible(True)
            fig.canvas.draw_idle()
        else:
            if annot.get_visible():
                annot.set_visible(False)
                fig.canvas.draw_idle()

fig.canvas.mpl_connect("motion_notify_event", on_move)

plt.show()
