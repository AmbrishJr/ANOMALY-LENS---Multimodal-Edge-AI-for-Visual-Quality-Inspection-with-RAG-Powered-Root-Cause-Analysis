"""
STEP 5 — Build the RAG knowledge base (Phase 2)
Run once (re-run any time to rebuild).

Creates a local ChromaDB collection of historical metal-nut defect records.
The Causal Reasoning step retrieves the most similar past cases and grounds its
root-cause explanation in them, instead of the LLM guessing unaided.

ChromaDB runs embedded (no server) and ships its own embedding model, so this
has no extra dependency beyond `chromadb`.

Records are seeded knowledge, written for the MVTec `metal_nut` defect classes
(bent / color / flip / scratch) plus a few near-duplicates and edge cases so
retrieval has something to discriminate between.
"""

import json
from pathlib import Path

import chromadb

DB_PATH    = "./chroma_db"
COLLECTION = "defect_history"

# defect_type, description (what the inspector sees), cause, severity, action
RECORDS = [
    ("bent", "Metal nut body slightly bent along one axis; lug not coplanar with the base.",
     "Excessive press force or a worn forming die deforming the blank during the stamping step.",
     "HIGH",
     "Stop the line, inspect and replace the forming die, verify press tonnage against spec, quarantine the affected lot."),
    ("bent", "One mounting lug of the nut is deflected upward relative to the others.",
     "Part struck a fixture or guide rail while still hot and partially plastic after forming.",
     "HIGH",
     "Check conveyor guide-rail alignment and hand-off transfer timing; add a cooling dwell before the transfer."),
    ("bent", "Whole part shows a gentle curvature; sits rocking on a flat surface.",
     "Uneven quench / cooling causing differential contraction across the part.",
     "MEDIUM",
     "Review quench bath flow and temperature uniformity; straighten or scrap affected parts, do not ship."),
    ("bent", "Thread barrel tilted a few degrees off the central axis.",
     "Misaligned tapping spindle applying a side load during thread cutting.",
     "HIGH",
     "Re-indicate the tapping spindle, check collet runout, re-tap or scrap; 100% gauge the surrounding lot."),

    ("color", "Localised dark discolouration / stain on the top face of the nut.",
     "Residual cutting fluid or rust-preventive oil baked on during downstream heat exposure.",
     "MEDIUM",
     "Add or restore the degrease + rinse stage before heat; wipe-test parts; reprocess if the base metal is sound."),
    ("color", "Bluish heat-tint ring around the threaded hole.",
     "Local overheating from a dull tap generating excess friction heat.",
     "MEDIUM",
     "Replace the tap, reduce spindle speed or increase coolant flow at the tap; parts are usually functional but flag cosmetics."),
    ("color", "Patchy matte vs shiny areas across the surface, uneven finish.",
     "Inconsistent surface treatment / plating bath concentration or dwell time drift.",
     "LOW",
     "Check plating bath chemistry and immersion time; cosmetic only unless corrosion resistance is spec'd."),
    ("color", "Rainbow / oil-film sheen over part of the face.",
     "Thin contamination film from an over-oiled conveyor belt.",
     "LOW",
     "Reduce belt lubrication, add a wiper; clean parts, no functional impact."),
    ("color", "Rust-orange spotting in recesses and around the bore.",
     "Flash corrosion from humid storage without rust preventive after the wash stage.",
     "MEDIUM",
     "Apply rust-preventive immediately after wash, control storage humidity; de-rust and re-inspect or scrap pitted parts."),

    ("flip", "Nut presented upside-down: the chamfered / machined face is down and the flat face is up.",
     "Feeder bowl orientation track not rejecting wrong-side-up parts before the pick station.",
     "HIGH",
     "Re-tune the vibratory feeder orientation tooling and the wrong-orientation air-blow reject; add a vision orientation check."),
    ("flip", "Part orientation reversed on the pallet versus the reference part.",
     "Robot end-effector picked from a tumbled tote and did not re-orient before placing.",
     "HIGH",
     "Enable the pre-place orientation fixture or vision re-grip; audit upstream tote handling."),
    ("flip", "Assembly station sees the wrong datum surface because the nut is flipped.",
     "Missing or failed poka-yoke at the infeed that should physically block a flipped part.",
     "HIGH",
     "Repair / install the mechanical poka-yoke keying feature; 100% sort the suspect batch."),

    ("scratch", "Fine linear scratch across the top face, a few millimetres long.",
     "Metal-to-metal contact with a chute or hard tooling edge during transfer.",
     "MEDIUM",
     "Line contact points with UHMW / nylon, deburr sharp tooling edges, check part-to-part crowding on the conveyor."),
    ("scratch", "Cluster of parallel micro-scratches, same direction, on one face.",
     "Parts sliding against each other under vibration in an over-filled bin.",
     "LOW",
     "Reduce bin fill level, add dividers or foam, shorten accumulation time."),
    ("scratch", "Deep gouge with raised metal at the edge of the scratch.",
     "Trapped hard debris (swarf / grit) dragged across the surface by a gripper or fixture.",
     "HIGH",
     "Add fixture cleaning / air-blow between cycles, enclose the transfer, inspect grippers for embedded chips."),
    ("scratch", "Circular scuff / witness mark around the bore mouth.",
     "Tool withdrawal after tapping rubbing the bore entrance.",
     "LOW",
     "Add a small retract offset / dwell before withdrawal; usually cosmetic."),
    ("scratch", "Scratch concentrated on the lug tips only.",
     "Lugs contacting the guide rail as the part rotates on the conveyor.",
     "MEDIUM",
     "Widen or re-profile the guide rail, reduce conveyor speed at the bend."),

    ("good", "Uniform surface finish, all lugs coplanar, thread barrel concentric, no discolouration.",
     "Process within control limits.",
     "NONE",
     "No action. Part conforms; release to the next operation."),
    ("good", "Minor acceptable tool witness marks within cosmetic spec, dimensions in tolerance.",
     "Normal tooling contact, within the accepted cosmetic standard.",
     "NONE",
     "No action. Within spec; document if the customer requires cosmetic sign-off."),
]


def main():
    Path(DB_PATH).mkdir(exist_ok=True)
    client = chromadb.PersistentClient(path=DB_PATH)
    # rebuild cleanly
    try:
        client.delete_collection(COLLECTION)
    except Exception:
        pass
    col = client.create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})

    docs, metas, ids = [], [], []
    for i, (dtype, desc, cause, sev, action) in enumerate(RECORDS):
        # the embedded text is what retrieval matches against
        docs.append(f"Defect type: {dtype}. Observation: {desc} "
                    f"Likely cause: {cause} Severity: {sev}.")
        metas.append({"defect_type": dtype, "description": desc, "cause": cause,
                      "severity": sev, "action": action})
        ids.append(f"case_{i:03d}")

    col.add(documents=docs, metadatas=metas, ids=ids)

    by_type = {}
    for m in metas:
        by_type[m["defect_type"]] = by_type.get(m["defect_type"], 0) + 1

    print("=" * 60)
    print("  AnomalyLens+ — RAG knowledge base built")
    print("=" * 60)
    print(f"  path       : {Path(DB_PATH).resolve()}")
    print(f"  collection : {COLLECTION}")
    print(f"  records    : {len(RECORDS)}  {json.dumps(by_type)}")

    # smoke query
    q = col.query(query_texts=["upside down nut wrong orientation at assembly"],
                  n_results=2)
    print("\n  smoke query -> 'upside down nut wrong orientation at assembly'")
    for md, dist in zip(q["metadatas"][0], q["distances"][0]):
        print(f"    [{dist:.3f}] {md['defect_type']}: {md['description'][:70]}")
    print("\n➡️  Next: streamlit run app.py")


if __name__ == "__main__":
    main()
