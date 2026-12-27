"""Generate the toy knowledge graph and its annotated corpus (deterministic).

    python examples/toy_kg/make_toy.py            # rewrites kg/ and corpus/ next to this file

A synthetic, non-Wikidata KG in Portuguese: Brazilian football clubs, cities, athletes, stadiums and
competitions under http://example.org/kg/. The interesting part is the ambiguity: Santos, Fortaleza,
Vitoria, Sao Paulo, Cuiaba ... name both a club and a city; "Silva", "Santos" ... name many athletes.
Documents are template-generated (sports reports, city news, mixed sentences) with gold links, coarse
tags on 80% of mentions, and a few "NIL" mentions (clubs that are not in the KG).
"""

from __future__ import annotations

import json
import random
import re
import unicodedata
from pathlib import Path

HERE = Path(__file__).parent
NS = "http://example.org/kg/"
RES, PROP, CLS = NS + "resource/", NS + "prop/", NS + "class/"

STATES = {
    "SP": "São Paulo",
    "RJ": "Rio de Janeiro",
    "MG": "Minas Gerais",
    "RS": "Rio Grande do Sul",
    "PR": "Paraná",
    "SC": "Santa Catarina",
    "BA": "Bahia",
    "PE": "Pernambuco",
    "CE": "Ceará",
    "GO": "Goiás",
    "ES": "Espírito Santo",
    "MT": "Mato Grosso",
    "PA": "Pará",
    "AM": "Amazonas",
    "RN": "Rio Grande do Norte",
    "AL": "Alagoas",
    "MS": "Mato Grosso do Sul",
    "DF": "Distrito Federal",
}

CITIES = [
    ("Santos", "SP"),
    ("São Paulo", "SP"),
    ("Campinas", "SP"),
    ("Guarulhos", "SP"),
    ("Osasco", "SP"),
    ("Sorocaba", "SP"),
    ("Ribeirão Preto", "SP"),
    ("Santo André", "SP"),
    ("Bragança Paulista", "SP"),
    ("Mirassol", "SP"),
    ("Novo Horizonte", "SP"),
    ("Itu", "SP"),
    ("Rio de Janeiro", "RJ"),
    ("Niterói", "RJ"),
    ("Belo Horizonte", "MG"),
    ("Uberlândia", "MG"),
    ("Juiz de Fora", "MG"),
    ("Porto Alegre", "RS"),
    ("Caxias do Sul", "RS"),
    ("Pelotas", "RS"),
    ("Curitiba", "PR"),
    ("Londrina", "PR"),
    ("Maringá", "PR"),
    ("Florianópolis", "SC"),
    ("Criciúma", "SC"),
    ("Chapecó", "SC"),
    ("Joinville", "SC"),
    ("Salvador", "BA"),
    ("Recife", "PE"),
    ("Fortaleza", "CE"),
    ("Goiânia", "GO"),
    ("Vitória", "ES"),
    ("Cuiabá", "MT"),
    ("Belém", "PA"),
    ("Manaus", "AM"),
    ("Natal", "RN"),
    ("Maceió", "AL"),
    ("Campo Grande", "MS"),
    ("Brasília", "DF"),
    ("Blumenau", "SC"),
    ("Santa Maria", "RS"),
    ("Guarani", "MG"),
]
# the city (second field) of each club is looked up by name; "alias" is how newspapers write it
CLUBS = [
    ("Santos Futebol Clube", "Santos", "Santos"),
    ("Palmeiras", "São Paulo", None),
    ("Sport Club Corinthians Paulista", "São Paulo", "Corinthians"),
    ("São Paulo Futebol Clube", "São Paulo", "São Paulo"),
    ("Guarani Futebol Clube", "Campinas", "Guarani"),
    ("Associação Atlética Ponte Preta", "Campinas", "Ponte Preta"),
    ("Red Bull Bragantino", "Bragança Paulista", "Bragantino"),
    ("Santo André Esporte Clube", "Santo André", "Santo André"),
    ("Mirassol Futebol Clube", "Mirassol", "Mirassol"),
    ("Grêmio Novorizontino", "Novo Horizonte", "Novorizontino"),
    ("Ituano Futebol Clube", "Itu", "Ituano"),
    ("Clube de Regatas do Flamengo", "Rio de Janeiro", "Flamengo"),
    ("Fluminense Football Club", "Rio de Janeiro", "Fluminense"),
    ("Club de Regatas Vasco da Gama", "Rio de Janeiro", "Vasco"),
    ("Botafogo de Futebol e Regatas", "Rio de Janeiro", "Botafogo"),
    ("Botafogo Futebol Clube (SP)", "Ribeirão Preto", "Botafogo"),
    ("Clube Atlético Mineiro", "Belo Horizonte", "Atlético"),
    ("Cruzeiro Esporte Clube", "Belo Horizonte", "Cruzeiro"),
    ("Uberlândia Esporte Clube", "Uberlândia", "Uberlândia"),
    ("Grêmio Foot-Ball Porto Alegrense", "Porto Alegre", "Grêmio"),
    ("Sport Club Internacional", "Porto Alegre", "Inter"),
    ("Esporte Clube Juventude", "Caxias do Sul", "Juventude"),
    ("Clube Athletico Paranaense", "Curitiba", "Athletico"),
    ("Coritiba Foot Ball Club", "Curitiba", "Coxa"),
    ("Londrina Esporte Clube", "Londrina", "Londrina"),
    ("Figueirense Futebol Clube", "Florianópolis", "Figueirense"),
    ("Criciúma Esporte Clube", "Criciúma", "Criciúma"),
    ("Associação Chapecoense de Futebol", "Chapecó", "Chapecoense"),
    ("Esporte Clube Bahia", "Salvador", "Bahia"),
    ("Esporte Clube Vitória", "Salvador", "Vitória"),
    ("Sport Club do Recife", "Recife", "Sport"),
    ("Fortaleza Esporte Clube", "Fortaleza", "Fortaleza"),
    ("Ceará Sporting Club", "Fortaleza", "Ceará"),
    ("Goiás Esporte Clube", "Goiânia", "Goiás"),
    ("Atlético Clube Goianiense", "Goiânia", "Atlético"),
    ("Cuiabá Esporte Clube", "Cuiabá", "Cuiabá"),
    ("Clube do Remo", "Belém", "Remo"),
    ("Paysandu Sport Club", "Belém", "Paysandu"),
    ("América Futebol Clube (RN)", "Natal", "América"),
    ("Club de Regatas Brasil", "Maceió", "CRB"),
]
CHAMPS = [
    ("Campeonato Brasileiro Série A", "Brasileirão"),
    ("Campeonato Brasileiro Série B", "Série B"),
    ("Copa do Brasil", None),
    ("Copa Libertadores da América", "Libertadores"),
    ("Campeonato Paulista", "Paulistão"),
    ("Campeonato Carioca", "Cariocão"),
    ("Campeonato Gaúcho", "Gauchão"),
    ("Campeonato Mineiro", None),
    ("Copa do Nordeste", None),
    ("Campeonato Catarinense", None),
]
STADIUMS = [
    ("Estádio Urbano Caldeira", "Santos", "Vila Belmiro", "Santos Futebol Clube"),
    ("Allianz Parque", "São Paulo", None, "Palmeiras"),
    ("Neo Química Arena", "São Paulo", "Itaquerão", "Sport Club Corinthians Paulista"),
    ("Estádio do Morumbi", "São Paulo", "Morumbi", "São Paulo Futebol Clube"),
    ("Estádio Brinco de Ouro", "Campinas", "Brinco de Ouro", "Guarani Futebol Clube"),
    ("Estádio do Maracanã", "Rio de Janeiro", "Maracanã", "Clube de Regatas do Flamengo"),
    ("Estádio Nilton Santos", "Rio de Janeiro", "Engenhão", "Botafogo de Futebol e Regatas"),
    ("Mineirão", "Belo Horizonte", None, "Cruzeiro Esporte Clube"),
    ("Arena do Grêmio", "Porto Alegre", None, "Grêmio Foot-Ball Porto Alegrense"),
    ("Estádio Beira-Rio", "Porto Alegre", "Beira-Rio", "Sport Club Internacional"),
    ("Ligga Arena", "Curitiba", None, "Clube Athletico Paranaense"),
    ("Arena Fonte Nova", "Salvador", "Fonte Nova", "Esporte Clube Bahia"),
    ("Estádio Castelão", "Fortaleza", "Castelão", "Fortaleza Esporte Clube"),
    ("Arena Pantanal", "Cuiabá", None, "Cuiabá Esporte Clube"),
    ("Estádio Heriberto Hülse", "Criciúma", "Heriberto Hülse", "Criciúma Esporte Clube"),
    ("Estádio Mangueirão", "Belém", "Mangueirão", "Paysandu Sport Club"),
]
FIRST = [
    "Rafael",
    "Lucas",
    "Gabriel",
    "Mateus",
    "Bruno",
    "Thiago",
    "Felipe",
    "Diego",
    "Carlos",
    "André",
    "João",
    "Pedro",
    "Vinícius",
    "Leandro",
    "Rodrigo",
    "Caio",
    "Henrique",
    "Marcos",
    "Paulo",
    "Gustavo",
]
LAST = [
    "Silva",
    "Santos",
    "Souza",
    "Oliveira",
    "Pereira",
    "Costa",
    "Rodrigues",
    "Almeida",
    "Nascimento",
    "Lima",
    "Ferreira",
    "Gomes",
    "Ribeiro",
    "Carvalho",
    "Martins",
    "Barbosa",
    "Rocha",
    "Dias",
    "Moreira",
    "Cardoso",
]
POS = ["goleiro", "zagueiro", "lateral", "volante", "meia", "atacante"]
NIL_CLUBS = ["Real Madrid", "Boca Juniors", "Benfica", "Peñarol"]


def slug(s: str) -> str:
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]+", "_", s).strip("_")


def lit(s: str, lang: str | None = "pt") -> str:
    return json.dumps(s, ensure_ascii=False) + (f"@{lang}" if lang else "")


class KG:
    def __init__(self, rng: random.Random):
        self.rng = rng
        self.ents: dict[str, dict] = {}  # slug -> record
        self.lines: list[str] = []

    def add(self, key: str, label: str, cls: str, desc: str, aliases=(), tag="MISC", **rel):
        self.ents[key] = {
            "uri": RES + key,
            "label": label,
            "cls": cls,
            "desc": desc,
            "aliases": list(aliases),
            "tag": tag,
            "rel": rel,
        }
        return self.ents[key]


def build_kg(rng: random.Random) -> KG:
    kg = KG(rng)
    for code, name in STATES.items():
        kg.add(
            f"estado_{slug(name)}", name, "Estado", f"Estado brasileiro, sigla {code}.", tag="LOC"
        )
    city_key = {}
    for name, code in CITIES:
        k = f"cidade_{slug(name)}"
        city_key[name] = k
        kg.add(
            k,
            name,
            "Cidade",
            f"Município brasileiro do estado de {STATES[code]}, com prefeitura, escolas, ruas e trânsito próprios.",
            tag="LOC",
            emEstado=f"estado_{slug(STATES[code])}",
        )
    champ_key = {}
    for name, alias in CHAMPS:
        k = f"competicao_{slug(name)}"
        champ_key[name] = k
        kg.add(
            k,
            name,
            "Campeonato",
            "Competição de futebol com rodadas, tabela de classificação, rebaixamento e final.",
            [alias] if alias else [],
            tag="MISC",
        )
    club_key = {}
    for i, (name, city, alias) in enumerate(CLUBS):
        k = f"clube_{slug(name)}"
        club_key[name] = k
        champs = [CHAMPS[0][0], CHAMPS[2][0]] if i % 3 == 0 else [CHAMPS[1][0], CHAMPS[2][0]]
        state_champ = {
            "SP": CHAMPS[4][0],
            "RJ": CHAMPS[5][0],
            "RS": CHAMPS[6][0],
            "MG": CHAMPS[7][0],
            "SC": CHAMPS[9][0],
            "BA": CHAMPS[8][0],
            "PE": CHAMPS[8][0],
            "CE": CHAMPS[8][0],
        }
        st = dict(CITIES)[city]
        if st in state_champ:
            champs.append(state_champ[st])
        kg.add(
            k,
            name,
            "Clube",
            f"Clube de futebol de {city}, com torcida, técnico, elenco e jogos no campeonato.",
            [alias] if alias else [],
            tag="ORG",
            sediadoEm=city_key[city],
            disputa=[champ_key[c] for c in champs],
        )
    for name, city, alias, club in STADIUMS:
        k = f"estadio_{slug(name)}"
        kg.add(
            k,
            name,
            "Estadio",
            f"Estádio de futebol em {city}, com arquibancada e gramado, casa do {club}.",
            [alias] if alias else [],
            tag="LOC",
            localizadoEm=city_key[city],
            estadioDe=club_key[club],
        )
    n = 0
    seen = set()
    clubs = list(club_key.values())
    while n < 150:
        name = f"{rng.choice(FIRST)} {rng.choice(LAST)}"
        if name in seen:
            continue
        seen.add(name)
        club = clubs[n % len(clubs)] if n < len(clubs) * 3 else rng.choice(clubs)
        city = rng.choice(list(city_key))
        pos = rng.choice(POS)
        kg.add(
            f"atleta_{slug(name)}",
            name,
            "Atleta",
            f"Jogador de futebol, {pos}, nascido em {city}, joga no {kg.ents[club]['label']}, marca gols e dá assistências.",
            [name.split()[-1]],
            tag="PER",
            atuaPor=club,
            nasceuEm=city_key[city],
        )
        n += 1
    # an English label that the pt build must ignore, and a nickname alias
    kg.ents["cidade_sao_paulo"]["en"] = "Sao Paulo (city)"
    return kg


def turtle(kg: KG) -> str:
    out = [
        f"@prefix ex: <{RES}> .",
        f"@prefix p: <{PROP}> .",
        f"@prefix c: <{CLS}> .",
        "@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .",
        "@prefix skos: <http://www.w3.org/2004/02/skos/core#> .",
        "@prefix dct: <http://purl.org/dc/terms/> .",
        "",
        "# class hierarchy",
        "c:Clube rdfs:subClassOf c:Organizacao .",
        "c:Atleta rdfs:subClassOf c:Pessoa .",
        "c:Cidade rdfs:subClassOf c:Local .",
        "c:Estado rdfs:subClassOf c:Local .",
        "c:Estadio rdfs:subClassOf c:Local .",
        "c:Campeonato rdfs:subClassOf c:Evento .",
        "",
    ]
    for k, e in kg.ents.items():
        t = [f"ex:{k} a c:{e['cls']} ;", f"  rdfs:label {lit(e['label'])} ;"]
        t += [f"  skos:altLabel {lit(a)} ;" for a in e["aliases"]]
        if "en" in e:
            t.append(f"  rdfs:label {lit(e['en'], 'en')} ;")
        t.append(f"  dct:description {lit(e['desc'])} ;")
        for p, v in e["rel"].items():
            for x in v if isinstance(v, list) else [v]:
                t.append(f"  p:{p} ex:{x} ;")
        t[-1] = t[-1][:-1] + "."
        out += t + [""]
    return "\n".join(out)


# ----- documents --------------------------------------------------------------------------------
class Doc:
    def __init__(self, doc_id: str):
        self.id, self.text, self.mentions = doc_id, "", []

    def add(self, s: str):
        self.text += s

    def ent(
        self, surface: str, uri: str | None, tag: str | None, rng: random.Random, p_tag: float = 0.8
    ):
        start = len(self.text)
        self.text += surface
        m = {"start": start, "end": start + len(surface), "surface": surface, "entity": uri}
        if tag and rng.random() < p_tag:
            m["tag"] = tag
        self.mentions.append(m)

    def record(self):
        return {"id": self.id, "text": self.text, "mentions": self.mentions}


def render(template: str, slots: dict, doc: Doc, rng: random.Random):
    for part in re.split(r"(\{\w+\})", template):
        m = re.fullmatch(r"\{(\w+)\}", part)
        if not m:
            doc.add(part)
            continue
        surface, uri, tag = slots[m.group(1)]
        doc.ent(surface, uri, tag, rng)


def make_docs(kg: KG, rng: random.Random, n: int) -> list[dict]:
    E = kg.ents
    clubs = [e for e in E.values() if e["cls"] == "Clube"]
    cities = [e for e in E.values() if e["cls"] == "Cidade"]
    athletes = [e for e in E.values() if e["cls"] == "Atleta"]
    champs = [e for e in E.values() if e["cls"] == "Campeonato"]
    stadiums = [e for e in E.values() if e["cls"] == "Estadio"]
    club_city = {e["uri"]: E[e["rel"]["sediadoEm"]] for e in clubs}

    def club_slot(e, full_p=0.3):
        surface = e["label"] if (not e["aliases"] or rng.random() < full_p) else e["aliases"][0]
        return (surface, e["uri"], "ORG")

    def city_slot(e):
        return (e["label"], e["uri"], "LOC")

    def athlete_slot(e, short_p=0.35):
        surface = e["label"].split()[-1] if rng.random() < short_p else e["label"]
        return (surface, e["uri"], "PER")

    def champ_slot(e):
        return (
            (e["aliases"][0] if e["aliases"] and rng.random() < 0.4 else e["label"]),
            e["uri"],
            "MISC",
        )

    sports = [
        "{A} marcou duas vezes e o {C1} venceu o {C2} pelo {CH}.",
        "O técnico do {C1} elogiou {A} após a vitória sobre o {C2} na rodada do {CH}.",
        "{A}, do {C1}, foi expulso no jogo contra o {C2} e desfalca a equipe na tabela do {CH}.",
        "Com gol de {A}, o {C1} avançou no {CH} e a torcida comemorou a classificação.",
        "O {C1} empatou com o {C2} em casa e {A} perdeu um pênalti no segundo tempo.",
    ]
    civic = [
        "O prefeito de {CITY} inaugurou uma escola perto de {CITY2} e prometeu obras nas ruas.",
        "A chuva forte em {CITY} deixou ruas alagadas e o trânsito parado até {CITY2}.",
        "Moradores de {CITY} protestam contra o aumento da tarifa de ônibus na prefeitura.",
        "A câmara de vereadores de {CITY} aprovou o orçamento e a nova lei de trânsito.",
    ]
    mixed = [
        "{A} nasceu em {CITY} e hoje joga no {C1}, que disputa o {CH}.",
        "O estádio {S} fica em {CITY} e é a casa do {C1}, que recebe o {C2} no domingo.",
        "O atacante {A} deixou {CITY} cedo e brilha no {C1}, líder do {CH}.",
    ]
    docs = []
    for i in range(n):
        d = Doc(f"d{i:04d}")
        r = rng.random()
        if r < 0.55:
            tpl = rng.choice(sports)
            c1, c2 = rng.sample(clubs, 2)
            # prefer players of the first club so the graph agrees with the text most of the time
            pool = [
                a for a in athletes if a["rel"]["atuaPor"] == c1["uri"].rsplit("/", 1)[-1]
            ] or athletes
            a = rng.choice(pool) if rng.random() < 0.8 else rng.choice(athletes)
            slots = {
                "A": athlete_slot(a),
                "C1": club_slot(c1),
                "C2": club_slot(c2),
                "CH": champ_slot(rng.choice(champs)),
            }
        elif r < 0.80:
            tpl = rng.choice(civic)
            # half of the news pieces are about cities that share their name with a club
            namesakes = [
                c
                for c in cities
                if any(e["aliases"] and e["aliases"][0] == c["label"] for e in clubs)
            ]
            c1 = rng.choice(namesakes) if rng.random() < 0.6 else rng.choice(cities)
            c2 = rng.choice(cities)
            slots = {"CITY": city_slot(c1), "CITY2": city_slot(c2)}
        else:
            tpl = rng.choice(mixed)
            c1, c2 = rng.sample(clubs, 2)
            st = rng.choice(stadiums)
            home = E[st["rel"]["estadioDe"]] if "{S}" in tpl else c1
            a = rng.choice(
                [a for a in athletes if a["rel"]["atuaPor"] == home["uri"].rsplit("/", 1)[-1]]
                or athletes
            )
            city = club_city[home["uri"]] if rng.random() < 0.7 else rng.choice(cities)
            slots = {
                "A": athlete_slot(a),
                "C1": club_slot(home, 0.2),
                "C2": club_slot(c2),
                "S": (st["aliases"][0] if st["aliases"] else st["label"], st["uri"], "LOC"),
                "CITY": city_slot(city),
                "CH": champ_slot(rng.choice(champs)),
            }
        render(tpl, slots, d, rng)
        if rng.random() < 0.12:  # a club that is not in the KG: gold = null
            d.add(" O resultado também afetou o ")
            d.ent(rng.choice(NIL_CLUBS), None, "ORG", rng)
            d.add(".")
        docs.append(d.record())
    return docs


def write_jsonl(path: Path, docs: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(d, ensure_ascii=False) + "\n" for d in docs), encoding="utf-8"
    )


def main() -> None:
    rng = random.Random(7)
    kg = build_kg(rng)
    (HERE / "kg").mkdir(exist_ok=True)
    (HERE / "kg" / "toy.ttl").write_text(turtle(kg), encoding="utf-8")
    # a delta: one new club and one new athlete (applied by the smoke test / docs)
    new_club = RES + "clube_inter_de_limeira"
    new_ath = RES + "atleta_igor_limeira"
    (HERE / "kg" / "delta.nt").write_text(
        "\n".join(
            [
                f'<{new_club}> <http://www.w3.org/2000/01/rdf-schema#label> "Associação Atlética Internacional de Limeira"@pt .',
                f'<{new_club}> <http://www.w3.org/2004/02/skos/core#altLabel> "Inter de Limeira"@pt .',
                f"<{new_club}> <http://www.w3.org/1999/02/22-rdf-syntax-ns#type> <{CLS}Clube> .",
                f'<{new_ath}> <http://www.w3.org/2000/01/rdf-schema#label> "Igor Limeira"@pt .',
                f"<{new_ath}> <http://www.w3.org/1999/02/22-rdf-syntax-ns#type> <{CLS}Atleta> .",
                f"<{new_ath}> <{PROP}atuaPor> <{new_club}> .",
                "",
            ]
        ),
        encoding="utf-8",
    )
    docs = make_docs(kg, rng, 220)
    write_jsonl(HERE / "corpus" / "train.jsonl", docs[:140])
    write_jsonl(HERE / "corpus" / "dev.jsonl", docs[140:170])
    write_jsonl(HERE / "corpus" / "test.jsonl", docs[170:])
    ml = sum(len(d["mentions"]) for d in docs)
    print(f"{len(kg.ents)} entities, {len(docs)} documents, {ml} mentions")


if __name__ == "__main__":
    main()
