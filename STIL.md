# Stil

Regeln für das Aussehen der Spielwelt. Sie gelten für alles, was man sieht: Boden, Steine, Bäume, Pflanzen und was noch dazukommt, bei neuen Dingen und bei Änderungen an bestehenden.

## Grundsätze

- **Pixelart.** Texturen sind kleine Pixelraster (32 × 32), die mit Nächster-Nachbar-Skalierung vergrößert werden. Keine weiche oder bilineare Hochskalierung.
- **Ruhig statt verrauscht.** Jede Textur verwendet eine kurze Palette aus nahen Tönen (`Palette::ramp`, `Palette::colors`). Die meisten Pixel nutzen die mittleren drei Töne, die äußeren Töne sind für Akzente.
- **Farbton in der Palette, Helligkeit am Rand.** In der Palette gehen Lichter leicht Richtung Gelb, Schatten leicht Richtung Blau (`hue_shift`). Schattenränder behalten den Farbton und werden nur etwas dunkler.
- **Keine Wegmarken.** Eine Textur wiederholt sich auf jeder Blockfläche. Formen und Akzente sind deshalb gleichmäßig verteilt (je eine an zufälliger Stelle in einem Raster, `t::lumps`, `t::scatter`), etwa gleich groß und nur wenig heller oder dunkler als ihre Nachbarn. Einzelne auffällige Formen, Häufungen und Lücken lassen das Kachelmuster erkennen, ebenso große weiche Hell-Dunkel-Flecken. Texturen mit Licht von oben links werden nicht gespiegelt.
- **Keine Zeilen.** Linien und Fugen haben keine gemeinsame Richtung, weder 0°/90° noch 45°, sondern laufen ungleichmäßig in wechselnden Winkeln. Lange gerade Fugenstücke wirken künstlich. Der Test `terrain_textures_follow_perception_rules` misst beides und listet begründete Ausnahmen (Rinde, Grasseite).
- **Kein Boden sticht heraus.** Stein, Erde, Gras und Sand haben ähnlich wenig Kontrast (Muster unter etwa 3 ΔL*) und neutrale Farben. Stein ist grau, nicht violett.
- **Keine geraden Grenzen zwischen Böden.** Natürlicher Boden hat einen Rang (`as_ground`). Der höhere wächst mit unregelmäßigem Rand (`procedural_texture/margin.rs`) über den niedrigeren: Schnee über Gras über Sand über Erde über Kies über Stein. Neue Bodenblöcke brauchen nur einen Rang, keine eigenen Übergangstexturen.
- **Nur ganze Blöcke.** Boden und Stämme bestehen aus ganzen Würfeln. Halbe Blöcke (2×2×2) an Hängen und Kanten wirken fremd.
- **Wenig Streifen an Hängen.** Was über die Seite hängt (Gras), bedeckt etwa einen halben Block. Bei einem schmaleren Rand wären Hänge fast ganz braun.
- **Alles prozedural.** Texturen entstehen aus Knotengraphen (`base/src/procedural_texture`) und werden über den Namen des Blocks registriert. Keine handgemalten Bilddateien für Blöcke.

## Gemütlich

Die Welt soll zum Verweilen einladen. Das gilt für alles Sichtbare:

- **Rund statt spitz.** Was dünn und spitz nach außen steht, wirkt wie ein Stachel. Formen haben einen runden, geschlossenen Umriss und stumpfe Enden, von der Seite und von oben.
- **Fast so ruhig wie der Boden.** Benachbarte Pixel unterscheiden sich im Mittel um höchstens etwa 3 ΔL*, sonst flimmert die Fläche. Einzelne Formen bleiben trotzdem erkennbar.
- **Farben vom Boden aus.** Was aus dem Boden wächst oder auf ihm liegt, geht von dessen Farbton aus und wird nach oben etwas heller, nicht kühler oder bläulich. Akzente sind pastellig und warm, ohne grelle Töne und ohne reines Weiß.
- **Viel Kleines statt eines Großen.** Mehrere kleine Akzente in verschiedenen Höhen oder an verschiedenen Stellen wirken ruhiger als ein großer.
- **In Gruppen, mit Platz dazwischen.** In der Welt steht Gleiches zusammen, dazwischen liegen freie Wege. Nichts bildet Wände, die die Sicht nehmen. Innerhalb einer Textur gilt dagegen „Keine Wegmarken“: Dort sind Formen gleichmäßig verteilt.
- **Gestreut statt gekreuzt.** Was aus einzelnen Flächen besteht, verteilt sie im Block, statt sie in der Mitte zu kreuzen. Position, Richtung und Neigung sind zufällig, aber gequantelt. Nie liegen zwei Flächen in derselben Ebene, sonst flimmern sie.
- **Varianten aus Teilen.** Nichts wird skaliert, alle Pixel der Welt sind gleich groß. Unterschiede entstehen durch die Anordnung, mehrere Texturteile und den Farbton.
- **Alles steht im Boden.** Zum Boden hin werden Dinge weich dunkler, aber nicht schwarz.
- **Wind im Takt.** Böen ziehen als Wellen über das Land (`wind.glsl`). Was nah beieinander steht, neigt sich deshalb gemeinsam, einen Augenblick nach dem Nachbarn davor; weiter entfernt ist die Bewegung eine andere. Laub und Pflanzen folgen demselben Wind. Wurzeln stehen still, Spitzen bewegen sich am meisten.
- **Nichts springt beim Gehen.** Flächen tauchen nicht auf und verschwinden nicht, nur weil sich der Blickwinkel oder der Abstand ändert. Das wirkt wie ein schlechtes LOD.
- **Unabhängig von den Nachbarn.** Was nebenan steht, ändert das Aussehen nicht und wird dafür nicht abgefragt. Ausnahmen sind Übergänge zwischen Böden, Flüssigkeiten und die weiche Verdeckung (AO) an Blöcken und Laub, die ohne Nachbarn nicht möglich sind.

## Pixel

- **Keine einzelnen Pixel.** Das gilt für alle Texturen:
  - keine einzelnen Flecken in einer anderen Farbe;
  - keine freistehenden Krümel;
  - keine 1-px-Löcher;
  - keine Stummel aus 1–2 Pixeln, die aus einer geraden Kante ragen.

  Jede gerenderte Textur durchläuft deshalb die Bereinigung in `procedural_texture/finish.rs`. Flecken werden pro Ebene entfernt, bevor Overlays darübergelegt werden. So bleiben kleine Formen aus mehreren Tönen in einer eigenen Ebene erhalten, zum Beispiel Erz-Nuggets.
- **Körnung 10 %.** Die einzige Ausnahme von „keine einzelnen Pixel“: Nach der Bereinigung bekommt jede Textur feines Korn wie Pixelhains „Körnung“ (`grained`). Etwa ein Viertel der Pixel wird um eine Schattierung von 6/255 heller oder dunkler. Das ist zu schwach, um als Fleck zu wirken. Die Farben bleiben flach, und jeder Ton hat höchstens drei Schattierungen. Schnee hat ausschließlich hellere Körner (`lightly_grained`): Dunkle Körner wirken auf Weiß, zusammen mit der Umgebungsverdeckung (AO) an den Blockkanten, wie Schmutz.
- **Akzente als Gruppen.** Wer Akzente will (Kiesel, Büschel, Nuggets), setzt Stempel aus mehreren Pixeln (`Stamp::pixels`), keine Einzelpixel: Kiesel aus 2–4 Pixeln, Grasbüschel als kleine gezeichnete Halmgruppen.
- **Dünne Linien nur mit Absicht.** 1 px breite Linien sind für Stängel, Blattrippen und Fichtennadeln erlaubt, wenn sie mindestens 3 Pixel lang sind. Grashalme sind breiter (siehe [Pflanzen](#pflanzen)).

## Umrisse

- **Organische Formen sind rund.** Blätter haben runde Enden, keine Spitzen. Laub-Sprites verwenden `smooth_outline()` (ein 3 × 3-Mehrheitsfilter): keine 1-px-Spitzen, keine eckig vorstehenden Blöcke, keine Kerben.
- **Diagonalen bleiben erhalten.** Umrisse dürfen nicht kantig werden. Regeln, die diagonale Spitzen oder Treppen abschneiden, wirken „blocky“.

## Pflanzen

Was die Regeln unter [Gemütlich](#gemütlich) für Pflanzen heißen:

- **Büschel sind Polster.** In der Mitte sind sie hoch, zu den Seiten niedriger. Halme sind 2–3 px breit, neigen sich und enden stumpf.
- **Grün des Grasbodens.** Halme haben die Töne des Bodens und wenig Kontrast zueinander. Sie müssen aber erkennbar bleiben, sonst sieht Gras wie ein Busch aus.
- **Kleine Blüten.** Sie sind 4–8 px breit, höchstens ein Viertel Block. Mehrere sitzen auf einem runden Blattpolster.
- **6 Flächen.** Alle Arten sind gleich aufgebaut (`PlantShape`): Raster von ⅛ Block, Richtungen in Stufen von 22,5°, jede Fläche eine andere. Bei Farnen gehen die Wedel von der Mitte aus.
- **Viel Gras ohne Blüten.** Gras gibt es in mehreren Formen, auch 2 Blöcke hoch. Hohes Gras bildet kleine Gruppen, dazwischen liegt niedriger Bewuchs. Auf grünen Bergen ist tiefes Gras häufiger.
- **Keine Nadeln.** Flächen, die man fast genau von der Kante sieht, zeichnet der Shader nicht.

## Wasser

- **Ruhig und klar.** Kleine Wellen, längliche und runde Flecken statt Linien (`liquid_wave.glsl`).
- **Glatt, nicht gepixelt.** Wellen, Schaum und Lichtnetz haben kein Pixelraster und keine Tonstufen, ihre Ränder laufen weich aus. Pixel gehören zu den Blöcken.
- **Wasser bleibt unter der Kante.** Auch der höchste Wellenberg steigt nicht über die Oberkante der Uferblöcke (`LIQUID_SWELL_HEIGHT`).
- **Schmaler Schaumsaum am Ufer.** Er wandert langsam vor und zurück, ist am Rand am hellsten und innen durchsichtig. Ein breiter weißer Streifen wirkt wie Schnee.
- **Flach heißt durchsichtig.** Man sieht den Grund und darauf ein weiches Lichtnetz. Zur Tiefe wird das Wasser ruhig blau, ohne harte Kanten an den Stufen des Grundes.
- **Spiegelungen sind ein klares Bild, das die Wellen verbiegen.** Es entsteht wie in einem glatten Spiegel. Erst danach verschiebt es vor allem die sanfte Dünung, die kleinen Wellen nur in der Nähe und nur wenig. Bäume bleiben ganz und zerfallen nicht in Inseln oder Streifen. Wo der Bildschirm nichts mehr zeigt und nah vor der Kamera gehen sie in den Himmel über, nie mit einer Kante. Am Ufer, wo der Grund dicht hinter der Oberfläche liegt, steht statt der Spiegelung deckende Wasserfarbe, mit weichem Übergang.
- **Das Lichtnetz ist fein.** Dünne, weiche Linien, die kommen und gehen, auch unter Wasser. An Wänden ist es schwächer, in der Ferne verschwindet es. Dicke helle Linien wirken aufdringlich.
- **Unter Wasser ist die Oberfläche eine helle, wellige Decke.** Über dem Kopf ist sie ein Fenster zum Himmel, rundherum ein Spiegel. Lichtstrahlen fallen breit und weich herab, aber nur, wo die Sonne hinkommt. Zur Tiefe werden sie gleichmäßig schwächer, nie in Stufen.
- **Was man durch Wasser sieht, gehört zum Wasser.** Wolken, Sonne und Mond biegen sich mit den breiten Wellen und sind weich, nie gestochen scharf und nie in Fetzen (`liquid_sight.glsl`).

## Bäume

Was die Regeln unter [Gemütlich](#gemütlich) für Bäume heißen:

- **Kronen sind Wolken.** Laub sitzt in runden, flachen Polstern um die Enden der Äste, dazwischen bleiben Lücken für Himmel und Äste. Eine einzige große Kugel wirkt wie ein Klotz.
- **Licht zur Hälfte von der Krone.** Die Normale eines Kissens liegt in der Mitte zwischen seiner eigenen Richtung und der Oberfläche der Krone (`CROWN_SHARE`). So wirkt die Krone rund, und man sieht trotzdem, wie die Blätter liegen.
- **Laub-Sprites sind runde Kissen.** Viele kleine, stumpfe Blätter bilden einige Klumpen, die oben heller sind. Nichts wird am Rand abgeschnitten. Fichtenzweige hängen und haben breite, stumpfe Finger.
- **Stamm aus ganzen Blöcken.** Stämme sind gerade Säulen, ein bis drei Blöcke breit. Schiefe oder dünner werdende Stämme hätten Stufen mit sichtbaren Schnittflächen. Die Schnittfläche des Stamms liegt immer unter Laub.
- **Äste nur im rechten Winkel.** Äste, Zweige und Wurzeln sind wenige gerade Stücke entlang der Blockachsen (`BranchShape`), zur Spitze hin dünner. Schräge und krumme Äste haben zu viele Details. Rund sind nur die Laubpolster.
- **Vier Wurzeln, die dem Boden folgen.** Auf jeder Seite des Stamms läuft eine am Hang entlang und endet in der Erde, nie in der Luft. Bergauf verschwindet sie im Boden, über Klippen wächst sie nicht.
- **Laub steht fest und liegt locker.** Es dreht sich nie zur Kamera, das wirkt unnatürlich. Jeder Laubblock zeigt vier Kissen oder fünf Zweige, die verschieden geneigt sind und in die Nachbarblöcke ragen (`LeafPose` in `leaves.rs`). Flach auf der Krone liegende Kissen wirken zu glatt. Es wird nichts ausgeblendet.
- **Große Bäume selten.** Sie brauchen Platz und stehen weit auseinander, junge Bäume füllen die Lücken und halten Abstand zu dicken Stämmen.
- **Ein Farbton pro Baum.** Jeder Baum ist einheitlich dunkler, mittel oder heller, benachbarte ähneln sich.

## Schatten

- **Schatten gehören zum Block.** Wird ein Block entfernt oder gesetzt, ändert sich sein Schatten im selben Bild. Nichts blendet nach.
- **Weich und ruhig.** Ränder sind leicht weich, ohne Körnung und ohne Flimmern beim Gehen.

## Erscheinen

- **Neue Landschaft blendet ein.** Neue Cluster kommen in 0,4 s weich aus dem Dunst (`CLUSTER_FADE_IN_TIME`), nie auf einen Schlag und nie als Punktraster. Was der Spieler baut, ist sofort da.
