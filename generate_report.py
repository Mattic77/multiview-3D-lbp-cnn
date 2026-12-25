"""Generate the French TP report PDF from the specification and measured status."""

from __future__ import annotations

import csv
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import (
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "rapport_tp.pdf"


def read_results(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def main() -> None:
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(
        name="ReportTitle",
        parent=styles["Title"],
        alignment=TA_CENTER,
        textColor=colors.HexColor("#17365d"),
        spaceAfter=14,
    ))
    styles.add(ParagraphStyle(
        name="Section",
        parent=styles["Heading2"],
        textColor=colors.HexColor("#1f4e79"),
        spaceBefore=10,
        spaceAfter=5,
    ))
    styles.add(ParagraphStyle(
        name="Small",
        parent=styles["BodyText"],
        fontSize=9,
        leading=12,
    ))

    document = SimpleDocTemplate(
        str(OUTPUT),
        pagesize=A4,
        rightMargin=2 * cm,
        leftMargin=2 * cm,
        topMargin=1.7 * cm,
        bottomMargin=1.7 * cm,
        title="Classification multi-vues d'objets 3D",
        author="Younes Hadli",
    )
    story = [
        Paragraph("Classification multi-vues d'objets 3D", styles["ReportTitle"]),
        Paragraph(
            "TP : LBP global, LBP multi-echelle et CNN sur des rendus "
            "d'objets 3D scannes",
            styles["Heading2"],
        ),
        Paragraph("Auteur : Younes Hadli | GitHub : Mattic77", styles["BodyText"]),
        Spacer(1, 10),
        Paragraph("Resume", styles["Section"]),
        Paragraph(
            "Ce travail etudie la classification de cinq familles d'objets a "
            "partir de composites couleur contenant six vues de chaque modele "
            "3D. Trois approches sont comparees : un descripteur LBP global "
            "avec plusieurs distances, des variantes spatiales et couleur du "
            "LBP, puis un CNN compact entraine de zero.",
            styles["BodyText"],
        ),
        Paragraph("Donnees et protocole", styles["Section"]),
        Paragraph(
            "Le protocole vise 128 modeles issus de Google Scanned Objects, "
            "repartis en chaussures, bouteilles/canettes/gobelets, sacs, jeux "
            "de societe et figurines. Un split stratifie fixe par graine "
            "contient 94 objets d'entrainement et 34 objets de test. Chaque "
            "maillage est rendu de face, de dos, a droite, a gauche, du dessus "
            "et du dessous ; les six images de 128 x 128 pixels sont "
            "concatenees en une image de 768 x 128 pixels. Le choix et "
            "l'etiquetage des 128 modeles sont manuels, car ces cinq classes "
            "ne sont pas fournies telles quelles par le jeu original.",
            styles["BodyText"],
        ),
        Paragraph("Methodes", styles["Section"]),
        Paragraph(
            "<b>Etude 1.</b> LBP uniforme global et classification 1-plus-proche-"
            "voisin avec L1, L2, Chi-2, intersection, Bhattacharyya, cosinus "
            "et Hellinger.<br/>"
            "<b>Etude 2.</b> Grilles 2x2, 3x3 et 4x4, pyramide 1x1+2x2, "
            "multi-rayon (R=1,2,3), representations gris, mosaique RGB et "
            "histogrammes par canal ; distance Chi-2.<br/>"
            "<b>Etude 3.</b> CNN convolutionnel compact entraine de zero, "
            "evalue sur dix graines aleatoires ; CUDA est utilise si disponible.",
            styles["BodyText"],
        ),
        Paragraph("Resultats de reference annonces", styles["Section"]),
    ]
    table_data = [
        ["Etude", "Valeur de reference indiquee"],
        ["LBP global", "76,47 % (L1) a 88,24 % (Chi-2)"],
        ["LBP spatial/couleur", "91,18 % (pyramide, gris ou couleur)"],
        ["CNN de zero", "76,77 % en moyenne ; 67,65-88,24 % sur 10 graines"],
    ]
    table = Table(table_data, colWidths=[5.2 * cm, 10.2 * cm], repeatRows=1)
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#17365d")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#b7c9d6")),
        ("BACKGROUND", (0, 1), (-1, -1), colors.HexColor("#f3f6f8")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("TOPPADDING", (0, 0), (-1, -1), 7),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
    ]))
    story.extend([
        table,
        Spacer(1, 6),
    ])
    global_results = read_results(
        ROOT / "01-objets3d-lbp" / "resultats" / "metriques.csv"
    )
    multiscale_results = read_results(
        ROOT / "02-objets3d-lbp-multiechelle" / "resultats" / "comparaison.csv"
    )
    cnn_results = read_results(ROOT / "03-objets3d-cnn" / "resultats" / "benchmark.csv")
    measurements: list[list[str]] = [["Mesure locale", "Exactitude"]]
    measurements.extend(
        [f"LBP global - {row['metric']}", f"{float(row['accuracy']):.2%}"]
        for row in global_results
    )
    measurements.extend(
        [
            f"LBP {row['mode']} - {row['color']}",
            f"{float(row['accuracy']):.2%}",
        ]
        for row in multiscale_results
    )
    if cnn_results:
        cnn_mean = sum(float(row["accuracy"]) for row in cnn_results) / len(cnn_results)
        measurements.append([f"CNN (moyenne sur {len(cnn_results)} graines)", f"{cnn_mean:.2%}"])
    if len(measurements) > 1:
        story.extend([
            Paragraph("Mesures locales disponibles", styles["Section"]),
            Table(measurements, colWidths=[10.2 * cm, 5.2 * cm]),
            Spacer(1, 6),
        ])
        status = (
            "Les mesures locales ci-dessus proviennent des CSV generes par les "
            "scripts. Elles sont separees des valeurs de reference du cahier "
            "des charges et ne sont pas forcees a les reproduire."
        )
    else:
        status = (
            "Important : ces pourcentages sont les valeurs communiquees dans "
            "followme.md. Aucun resultat CSV ni manifeste local n'est present ; "
            "ils n'ont donc pas ete recalcules dans cet environnement. Ce sont "
            "des references du cahier des charges, et non des mesures "
            "certifiees par cette execution."
        )
    story.extend([
        Paragraph(status, styles["Small"]),
        Paragraph("Analyse et limites", styles["Section"]),
        Paragraph(
            "Les valeurs de reference suggerent que la position des motifs "
            "dans les vues apporte davantage que la couleur seule. Les erreurs "
            "LBP residuelles sont signalees entre board_games et action_figures, "
            "deux classes ayant peu d'exemples. Le CNN entraine de zero est "
            "limite par le faible nombre d'objets par classe : ses resultats "
            "ne doivent pas etre interpretes comme une limite generale des "
            "reseaux convolutifs. Un split precis et une selection identique "
            "des maillages sont indispensables pour comparer ces chiffres.",
            styles["BodyText"],
        ),
        Paragraph("Reproductibilite et licence", styles["Section"]),
        Paragraph(
            "Les donnees doivent etre placees dans data/models/<categorie>/ ; "
            "les scripts creent ensuite le manifeste, les composites six-vues, "
            "les tableaux et les figures. Les modeles 3D ne sont pas inclus "
            "dans le depot. Google Scanned Objects est annonce sous licence "
            "CC BY 4.0 : toute redistribution doit conserver l'attribution et "
            "respecter les conditions de la licence.",
            styles["BodyText"],
        ),
        Spacer(1, 12),
        Paragraph(
            "Projet multiview-3D-lbp-cnn | Younes Hadli | @Mattic77",
            styles["Small"],
        ),
    ])

    def page_number(canvas, doc) -> None:
        canvas.saveState()
        canvas.setFont("Helvetica", 8)
        canvas.drawRightString(19 * cm, 1.1 * cm, f"Page {doc.page}")
        canvas.restoreState()

    document.build(story, onFirstPage=page_number, onLaterPages=page_number)
    print(f"Rapport PDF genere : {OUTPUT}")


if __name__ == "__main__":
    main()
