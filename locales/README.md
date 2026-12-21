# Eigene Sprachen hinzufügen / Adding Custom Languages (`locales/`)

Das KI Trainings-Studio lädt alle Sprachdateien (`*.json`) in diesem Ordner live zur Laufzeit über `/api/locales` — **ohne Neukompilierung**.

## Neue Sprache in 30 Sekunden anlegen
1. Kopiere `en.json` (oder `_template.json`) als `<sprachcode>.json` (z. B. `fr.json`, `es.json`, `it.json`, `nl.json`).
2. Passe oben `"lang"` (z. B. `"fr"`) und `"langName"` (z. B. `"Français"`) an.
3. Übersetze die strukturierten Bereiche (`nav`, `common`, `sources`, `datasets`, `hub`, `training`, `chat`, `vision`, `settings`).
4. Optional: Im Abschnitt `"strings"` kannst du **jeden beliebigen deutschen oder englischen UI-Text** als Schlüssel (`"Originaltext": "Übersetzung"`) direkt überschreiben. Nicht eingetragene Texte fallen automatisch sauber auf Englisch zurück.
5. In den **Einstellungen & Setup** auf **„Sprachen neu laden“** klicken (oder Browser aktualisieren) — die neue Sprache erscheint sofort in der Sprachauswahl!
