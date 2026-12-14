# Stil

Regeln für das Aussehen der Spielwelt. Sie gelten für neue Blöcke, Texturen und Pflanzen und für Änderungen an bestehenden.

## Grundsätze

- **Pixelart.** Texturen sind kleine Pixelraster (32 × 32), die mit Nächster-Nachbar-Skalierung vergrößert werden. Keine weiche oder bilineare Hochskalierung: Sie macht die Texturen matschig.
- **Ruhig statt verrauscht.** Jede Textur verwendet eine kurze Palette aus nahen Tönen (`Palette::ramp`). Die meisten Pixel nutzen die mittleren drei Töne, die äußeren Töne sind für Akzente.
- **Farbton in der Palette, Helligkeit am Rand.** In der Palette gehen Lichter leicht Richtung Gelb, Schatten leicht Richtung Blau (`hue_shift`). Schattenränder behalten den Farbton und werden nur etwas dunkler.
- **Alles prozedural.** Texturen entstehen aus Knotengraphen (`base/src/procedural_texture`) und werden über den Namen des Blocks registriert. Keine handgemalten Bilddateien für Blöcke.

## Pixel

- **Keine einzelnen Pixel.** Das gilt für alle Texturen:
  - keine einzelnen Flecken in einer anderen Farbe;
  - keine freistehenden Krümel;
  - keine 1-px-Löcher;
  - keine Stummel aus 1–2 Pixeln, die aus einer geraden Kante ragen.

  Jede gerenderte Textur durchläuft deshalb die Bereinigung in `procedural_texture/finish.rs`. Flecken werden pro Ebene entfernt, bevor Overlays darübergelegt werden. So bleiben kleine Formen aus mehreren Tönen in einer eigenen Ebene erhalten, zum Beispiel Erz-Nuggets.
- **Akzente als Gruppen.** Wer Akzente will (Kiesel, Büschel, Nuggets), setzt Stempel aus 2–4 Pixeln (`Stamp::pixels`), keine Einzelpixel.
- **Dünne Linien nur mit Absicht.** 1 px breite Linien sind für Halme, Stängel und Nadeln erlaubt, wenn sie mindestens 3 Pixel lang sind.
- **Gemütlich.** Weiche, runde Blattformen, keine stacheligen Sterne.

## Umrisse

- **Organische Formen sind rund.** Blätter haben runde Enden, keine Spitzen. Laub-Sprites verwenden `smooth_outline()` (ein 3 × 3-Mehrheitsfilter): keine 1-px-Spitzen, keine eckig vorstehenden Blöcke, keine Kerben.
- **Diagonalen bleiben erhalten.** Umrisse dürfen nicht kantig werden. Regeln, die diagonale Spitzen oder Treppen abschneiden, wirken „blocky“.
- **Schattenränder nur stellenweise.** `shadow_edges(maske)` dunkelt den Außenrand leicht ab (Helligkeit ×0.85, gleicher Farbton), nur dort, wo eine Noise-Maske es erlaubt (beim Laub etwa 60 % der Fläche). Ein durchgehender Rand wirkt gezeichnet. Randstücke unter 3 Pixeln entfallen.
