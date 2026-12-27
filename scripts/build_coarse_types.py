"""Build data/kb/coarse_types.parquet (qid, coarse) from P31/P279 closure over seed classes."""

import sys
import time

import duckdb

W = "http://www.wikidata.org/entity/"
SEEDS = {
    "PER": ["Q5", "Q15632617", "Q95074", "Q21070568"],
    "ORG": [
        "Q43229",
        "Q4830453",
        "Q783794",
        "Q476028",
        "Q847017",
        "Q12973014",
        "Q7278",
        "Q2385804",
        "Q17270000",
        "Q1194951",
        "Q327333",
        "Q6881511",
        "Q484652",
        "Q245065",
        "Q2659904",
        "Q15265344",
        "Q31855",
        "Q3918",
        "Q875538",
        "Q1530022",
        "Q11032",
    ],
    "LOC": [
        "Q2221906",
        "Q618123",
        "Q6256",
        "Q515",
        "Q486972",
        "Q82794",
        "Q56061",
        "Q15642541",
        "Q3624078",
        "Q35657",
        "Q107390",
        "Q1549591",
        "Q23442",
        "Q8502",
        "Q4022",
        "Q165",
        "Q5107",
        "Q123705",
        "Q532",
        "Q3957",
        "Q1620908",
        "Q12280",
        "Q16970",
        "Q41176",
        "Q811979",
        "Q2974842",
    ],
    "MISC": [
        "Q1656682",
        "Q1190554",
        "Q27020041",
        "Q34770",
        "Q41710",
        "Q386724",
        "Q838948",
        "Q618779",
        "Q13406554",
        "Q7725634",
        "Q11424",
        "Q5398426",
        "Q7889",
        "Q134556",
        "Q2431196",
        "Q1004",
        "Q4167410",
        "Q13442814",
        "Q49848",
        "Q16521",
        "Q8142",
        "Q17537576",
        "Q47461344",
        "Q431289",
    ],
}
# priority PER > ORG > LOC > MISC ; bit values
BIT = {"PER": 1, "ORG": 2, "LOC": 4, "MISC": 8}
# strong geographic classes beat ORG (countries/states are also "organization"/"polity" via the hierarchy)
LOC_STRONG = [
    "Q6256",
    "Q3624078",
    "Q515",
    "Q486972",
    "Q1549591",
    "Q35657",
    "Q107390",
    "Q82794",
    "Q56061",
    "Q7275",
    "Q15642541",
    "Q1620908",
    "Q5107",
    "Q23442",
    "Q8502",
    "Q1048835",
    "Q15284",
    "Q532",
    "Q3957",
]
# fallback for entities without any type: predicate signatures (outgoing unless marked in)
SIG = {
    "PER": {
        "out": [27, 106, 19, 20, 21, 22, 25, 26, 735, 69, 1412, 103, 140, 39, 102, 40],
        "in": [22, 25, 26, 40, 3373, 1038],
    },
    "ORG": {
        "out": [
            118,
            115,
            159,
            112,
            749,
            355,
            127,
            452,
            169,
            488,
            1830,
            1313,
            361,
            463,
            1454,
            856,
            1037,
        ],
        "in": [54, 108, 463, 264, 749, 355],
    },
    "LOC": {
        "out": [131, 30, 36, 47, 150, 421, 706, 610, 1376, 276, 206],
        "in": [131, 19, 20, 159, 495, 1376, 17, 740, 36, 150],
    },
    "MISC": {
        "out": [136, 57, 161, 577, 495, 364, 2047, 175, 86, 58, 162, 272, 1433, 856, 2563],
        "in": [1346, 166, 800],
    },
}
DEPTH = 6


def main(db="data/kb/wd5m.duckdb", out="data/kb/coarse_types.parquet"):
    t0 = time.time()
    c = duckdb.connect(db, read_only=True)
    c.execute("create temp table seed(uri varchar, bit int)")
    for k, qs in SEEDS.items():
        for q in qs:
            c.execute("insert into seed values (?,?)", [W + q, BIT[k]])
    for q in LOC_STRONG:
        c.execute("insert into seed values (?,?)", [W + q, 16])
    present = c.execute("select count(*) from seed join entities e on e.uri=seed.uri").fetchone()[0]
    print("seeds present in KB:", present, "of", sum(map(len, SEEDS.values())))
    c.execute(
        "create temp table tp as select t.entity, e.id as tid from types t join entities e on e.uri=t.type"
    )
    # mask(class) from seeds, then propagate to everything having a typed parent (depth-limited)
    c.execute(
        "create temp table m as select e.id, bit_or(s.bit) as mask from seed s join entities e on e.uri=s.uri group by 1"
    )
    for i in range(DEPTH):
        c.execute("""create or replace temp table m as
          select id, bit_or(mask) as mask from (
            select id, mask from m
            union all select tp.entity, m.mask from tp join m on m.id=tp.tid) group by 1""")
        print(
            f"iter {i + 1}: {c.execute('select count(*) from m').fetchone()[0]} labeled ({time.time() - t0:.0f}s)"
        )
    # predicate-signature fallback for untyped entities (no mask, no rdf:type edge)
    c.execute("create temp table sig(pid int, dir varchar, bit int)")
    for k, d in SIG.items():
        for dr in ("out", "in"):
            for n in d[dr]:
                c.execute(
                    "insert into sig select id, ?, ? from predicates where uri=?",
                    [dr, BIT[k], f"http://www.wikidata.org/prop/direct/P{n}"],
                )
    c.execute("""create temp table fb as select id, bit from (
        select id, bit, row_number() over (partition by id order by n desc, bit) r from (
          select x.src id, s.bit, count(*) n from edges x join sig s on s.pid=x.pred and s.dir='out' group by 1,2
          union all select x.dst, s.bit, count(*) from edges x join sig s on s.pid=x.pred and s.dir='in' group by 1,2)
        ) where r=1""")
    c.execute("""insert into m select fb.id, fb.bit from fb where fb.id not in (select id from m)
        and fb.id not in (select entity from types)""")
    print(
        "fallback labeled:",
        c.execute("select count(*) from fb where id not in (select entity from types)").fetchone()[
            0
        ],
    )
    c.execute(f"""create temp table res as select e.uri[{len(W) + 1}:] qid,
        case when mask&1>0 then 'PER' when mask&16>0 then 'LOC' when mask&2>0 then 'ORG' when mask&4>0 then 'LOC' else 'MISC' end coarse
        from m join entities e on e.id=m.id where e.uri like '{W}Q%'""")
    c.execute(f"copy res to '{out}' (format parquet)")
    print(
        c.execute("select coarse,count(*) from res group by 1").fetchall(),
        f"{time.time() - t0:.0f}s",
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
