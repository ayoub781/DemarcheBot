"""Niveau 3a : client MCP utilisé par l'agent.

La bibliothèque MCP est asynchrone (async/await) alors que notre boucle d'agent est
synchrone. Ce client fait le pont : une boucle asyncio tourne dans un fil d'exécution
à part, garde la connexion au serveur ouverte, et l'agent lui envoie ses demandes.
"""
import asyncio
import json
import os
import sys
import threading
import time

from mcp import Client, StdioServerParameters

import config


def nettoyer(schema):
    if isinstance(schema, list):
        return [nettoyer(x) for x in schema]
    if not isinstance(schema, dict):
        return schema
    s = {k: nettoyer(v) for k, v in schema.items() if k not in ("title", "default")}
    if "anyOf" in s:  # {"anyOf": [{"type": "integer"}, {"type": "null"}]} -> {"type": "integer"}
        types = [x for x in s.pop("anyOf") if x.get("type") != "null"]
        if len(types) == 1:
            s.update(types[0])
    return s


class ClientMCP:
    def __init__(self):
        self.parametres = StdioServerParameters(
            command=sys.executable, args=["-m", "src.mcp_server"],
            cwd=str(config.ROOT), env={**os.environ},
        )
        self._boucle = asyncio.new_event_loop()
        self._file: asyncio.Queue | None = None
        self._pret = threading.Event()
        self._erreur: BaseException | None = None
        self.outils = []          # outils découverts par tools/list
        threading.Thread(target=self._boucle.run_forever, daemon=True).start()
        asyncio.run_coroutine_threadsafe(self._session(), self._boucle)
        self._pret.wait()
        if self._erreur:
            raise RuntimeError(f"serveur MCP injoignable : {self._erreur}")

    async def _session(self):
        """Une seule tâche ouvre la connexion, traite les demandes une par une, puis ferme."""
        self._file = asyncio.Queue()
        try:
            async with Client(self.parametres) as client:
                self.outils = (await client.list_tools()).tools      # découverte
                self._pret.set()
                while True:
                    demande, futur = await self._file.get()
                    if demande is None:                            # fermeture
                        futur.set_result(None)
                        return
                    nom, args = demande
                    try:
                        futur.set_result(await client.call_tool(nom, args))
                    except Exception as e:
                        futur.set_exception(e)
        except BaseException as e:
            self._erreur = e
            self._pret.set()

    def _envoyer(self, demande):
        futur = self._boucle.create_future()
        self._boucle.call_soon_threadsafe(self._file.put_nowait, (demande, futur))
        return asyncio.run_coroutine_threadsafe(asyncio.wait_for(asyncio.shield(futur), 600),
                                                self._boucle).result()

    def appeler(self, nom: str, arguments: dict) -> str:
        """tools/call : renvoie le texte du résultat (ou de l'erreur)."""
        res = self._envoyer((nom, arguments))
        texte = "\n".join(c.text for c in res.content if getattr(c, "type", "") == "text")
        return f"Erreur dans {nom} : {texte}" if res.is_error else texte

    def schemas_ollama(self) -> list[dict]:
        """Convertit les outils découverts au format « function calling » d'Ollama.

        Le schéma généré par le serveur contient des détails techniques (title, default,
        anyOf avec null) absents du niveau 2 : on les retire pour que le LLM lise le même
        mode d'emploi qu'au niveau 2."""
        return [{"type": "function", "function": {
            "name": t.name, "description": t.description or "",
            "parameters": nettoyer(t.input_schema)}} for t in self.outils]

    def irreversibles(self) -> set[str]:
        """Outils que le serveur annonce comme destructifs (annotation MCP destructiveHint)."""
        return {t.name for t in self.outils if t.annotations and t.annotations.destructive_hint}

    def fermer(self):
        try:
            self._envoyer(None)
        except Exception:
            pass
        self._boucle.call_soon_threadsafe(self._boucle.stop)


if __name__ == "__main__":
    # Petit banc d'essai : temps d'un appel direct contre un appel via MCP
    from src import tools
    c = ClientMCP()
    print("Outils découverts :", [t.name for t in c.outils])
    print("Irréversibles :", c.irreversibles())
    n = 50
    t0 = time.perf_counter()
    for _ in range(n):
        tools.calculer_delais("2026-09-05", 3)
    direct = (time.perf_counter() - t0) / n * 1000
    t0 = time.perf_counter()
    for _ in range(n):
        c.appeler("calculer_delais", {"date_debut": "2026-09-05", "mois": 3})
    via_mcp = (time.perf_counter() - t0) / n * 1000
    print(f"calculer_delais : direct {direct:.3f} ms, via MCP {via_mcp:.2f} ms par appel")
    t0 = time.perf_counter()
    c.appeler("chercher_fiches", {"requete": "chauffe"})  # premier appel : chargement de la recherche
    print(f"premier chercher_fiches (chargement) : {time.perf_counter() - t0:.1f} s")
    c.fermer()
