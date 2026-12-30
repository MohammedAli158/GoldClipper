# Bundled fonts

All fonts in this folder are licensed under the SIL Open Font License 1.1
(OFL). Each family has its license text next to the font files. The files
come from the Google Fonts repository (https://github.com/google/fonts).

`build_font_map()` reads each family name from the font's name table (ID 1).
When a family has both Regular and Bold files, the map points at the Regular
face; libass can still use the other faces from this folder.

| Family | Files | License | Notes |
| --- | --- | --- | --- |
| Arimo | `Arimo-Regular.ttf`, `Arimo-Bold.ttf` | `Arimo-OFL.txt` | Substitute for Arial (metric-compatible). |
| Montserrat | `Montserrat-Regular.ttf`, `Montserrat-Bold.ttf` | `Montserrat-OFL.txt` | Requested font. |
| Roboto | `Roboto-Regular.ttf`, `Roboto-Bold.ttf` | `Roboto-OFL.txt` | Requested font. |
| Atkinson Hyperlegible | `AtkinsonHyperlegible-Regular.ttf`, `AtkinsonHyperlegible-Bold.ttf` | `AtkinsonHyperlegible-OFL.txt` | Substitute for Tiresias (low-vision friendly). |
| Open Sans | `OpenSans-Regular.ttf`, `OpenSans-Bold.ttf` | `OpenSans-OFL.txt` | Requested font. |
| Figtree | `Figtree-Regular.ttf`, `Figtree-Bold.ttf` | `Figtree-OFL.txt` | Substitute for Gibson (humanist sans). |
| Barlow Condensed | `BarlowCondensed-Regular.ttf`, `BarlowCondensed-Bold.ttf` | `BarlowCondensed-OFL.txt` | Requested font. |
| Bangers | `Bangers-Regular.ttf` | `Bangers-OFL.txt` | Substitute for Komika Axis (comic display). |
| Jost | `Jost-Regular.ttf`, `Jost-Bold.ttf` | `Jost-OFL.txt` | Substitute for Futura (geometric sans). |

Arial, Futura, Gibson, Komika Axis and Tiresias are proprietary fonts and
cannot be redistributed here. The OFL substitutes above are the closest
open alternatives. If you own a license for the originals, drop their
`.ttf`/`.otf` files into this folder and the family names will appear in
`list-fonts` automatically.
