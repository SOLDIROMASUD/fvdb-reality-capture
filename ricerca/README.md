# ricerca/pod-cleanH — copia fedele del fork usato sul pod per le prove di fusione ristretta (2026-11-05)

Base: commit 528956c (develop-fusione-robusta del fork). Sul pod l'albero era `/workspace/dev/cleanH/rc`. Qui ci sono solo i file diversi dal commit base:
`fvdb_reality_capture/tools/_tsdf_from_splats_dlnr.py` (con `TEST_FUSE_IDS`: fonde solo le viste indicate) e `_mesh_from_splats_dlnr.py`, piu' i `.bak` che ho trovato a fianco. Archivio di
ricerca, non ripulito di proposito; il codice vero di produzione sta nei branch `production`/`release/*`. Gli script che lo usano sono nel builder, branch `develop-ricerca-pod`, cartella `ricerca/`.
