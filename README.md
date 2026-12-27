# Unsere Winterlandschaft, realistisch

**▶ Hier spielen:** https://jensh-ai.github.io/winterlandschaft2/

Begehbare Winterlandschaft bei tiefer Sonne: Felsberg mit Rodelhang, gefrorener Teich, Holzbrücke, Dorf mit Weihnachtsmarkt. Weiterentwicklung der ursprünglichen [Winterlandschaft](https://github.com/jensh-ai/winterlandschaft): gleiche Welt, gleiche Figuren, gleicher Weihnachtsmann, aber mit vorausberechnetem Licht und realistischer Umgebung.

- Steuerung: links ziehen = gehen, rechts wischen = umschauen; am Rechner WASD + Maus. Schlitten: „Einsteigen“ (Taste E), nach der Landung „Aussteigen“ (Taste Q).
- „Grafik: hoch / leicht“ schaltet die Qualitätsstufe um. Zusätzlich passt sich die Auflösung an die Geschwindigkeit des Geräts an.
- Läuft als installierbare PWA, nach dem ersten Laden auch offline.

## So funktioniert es

Die Welt entsteht per Skript in Blender. Cycles berechnet dort das weiche Licht (Himmel, Laternen, vom Schnee zurückgeworfenes Licht) und den Sonnenschatten auf dem Boden. Im Browser kommen dazu:

| Teil | Technik |
|---|---|
| Boden | Lichttexturen aus Cycles, Schnee- und Felsstruktur im Shader |
| Häuser, Brücke, Laternen | Licht pro Eckpunkt aus Cycles, Sonne und Schatten in Echtzeit |
| Bäume in der Nähe | gebogene Astkarten, in Cycles gerenderte Äste |
| Wald ringsum | gerenderte Fichten in acht Ansichten |
| Berge und Himmel | Panorama aus Cycles |
| Eis | gespiegelte zweite Kamera, unscharf nach Rauheit |

- `site/index.html`: Spiel, Figuren, Steuerung
- `site/world.js`: Umgebung, Shader, Schatten, Spiegelung
- `site/world/`: aus Blender exportierte Daten
- `tools/`: Skripte, die diese Daten erzeugen

## Daten neu erzeugen

```sh
pip install bpy numpy scipy opencv-python-headless OpenEXR
cd tools && mkdir -p out
python3 world.py maps      # height field, normal map
python3 world.py assets    # panorama, trees
python3 world.py bake      # light
python3 export.py          # writes site/world/
```

Auf zwei CPU-Kernen dauert das zusammen etwa eine Stunde.

## Deployment

Jeder Push auf `main` veröffentlicht `site/` über GitHub Actions auf GitHub Pages.
