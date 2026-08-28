from __future__ import annotations

import hashlib
import os
import re
from pathlib import Path

import folium
import geopandas as gpd
import numpy as np
import streamlit as st
from folium.raster_layers import ImageOverlay
from PIL import Image
from rasterio import open as rio_open
from rasterio.transform import array_bounds, from_bounds
from rasterio.warp import calculate_default_transform, reproject, Resampling, transform_bounds
from shapely.geometry import Point
from streamlit_folium import st_folium

APP_DIR = Path(__file__).resolve().parent
DATA_DIR = APP_DIR / "datos" / "layers"
DEFAULT_PHOTO_ROOT = APP_DIR / "fotos" / "BASE GRAFICA"
DEFAULT_ORTHO_DIR = APP_DIR / "ortofoto"
CACHE_DIR = APP_DIR / ".visor_cache"
CACHE_DIR.mkdir(exist_ok=True)

LOTES_SHP = DATA_DIR / "LOTES_OLLANTA _ CODIFICADO.shp"
MANZANAS_SHP = DATA_DIR / "MANZANAS_OLLANTA _ CODIFICADO.shp"
SECTORES_SHP = DATA_DIR / "SHP_ SECTORES.shp"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

st.set_page_config(
    page_title="Visor territorial - Ollantaytambo",
    page_icon="🗺️",
    layout="wide",
)


def clean_code(value, width: int | None = None) -> str:
    """Normaliza códigos leídos desde DBF sin perder ceros a la izquierda."""
    if value is None:
        return ""
    text = str(value).strip()
    if text.endswith(".0") and text[:-2].isdigit():
        text = text[:-2]
    if width and text.isdigit():
        text = text.zfill(width)
    return text


def sector_number_from_code(code: str) -> int | None:
    code = clean_code(code)
    if not code:
        return None
    if code.isdigit():
        # 00500 -> 5; 00600 -> 6
        n = int(code)
        if n >= 100:
            return n // 100
        return n
    match = re.search(r"(\d+)", code)
    return int(match.group(1)) if match else None


@st.cache_data(show_spinner=False)
def load_layers():
    lotes = gpd.read_file(LOTES_SHP)
    manzanas = gpd.read_file(MANZANAS_SHP)
    sectores = gpd.read_file(SECTORES_SHP)

    # Mantener una versión original para mostrar atributos y una versión WGS84 para el mapa.
    for gdf in (lotes, manzanas):
        if "SECT" in gdf.columns:
            gdf["SECT"] = gdf["SECT"].map(lambda x: clean_code(x, 5))
        if "MZN" in gdf.columns:
            gdf["MZN"] = gdf["MZN"].map(lambda x: clean_code(x, 5))
        if "COD_MZ" in gdf.columns:
            gdf["COD_MZ"] = gdf["COD_MZ"].map(lambda x: clean_code(x, 3))

    if "LOTE" in lotes.columns:
        lotes["LOTE"] = lotes["LOTE"].map(lambda x: clean_code(x, 3))

    lotes["SECTOR_N"] = lotes["SECT"].map(sector_number_from_code)
    lotes["SECTOR_TXT"] = lotes["SECTOR_N"].map(
        lambda n: f"SECTOR {n}" if n is not None else "SIN SECTOR"
    )
    manzanas["SECTOR_N"] = manzanas["SECT"].map(sector_number_from_code)
    manzanas["SECTOR_TXT"] = manzanas["SECTOR_N"].map(
        lambda n: f"SECTOR {n}" if n is not None else "SIN SECTOR"
    )

    if lotes.crs is None or manzanas.crs is None or sectores.crs is None:
        raise ValueError("Una o más capas no tienen CRS definido.")

    return (
        lotes,
        manzanas,
        sectores,
        lotes.to_crs(4326),
        manzanas.to_crs(4326),
        sectores.to_crs(4326),
    )


def resolve_ortho_path(text: str) -> Path | None:
    if not text.strip():
        return None
    p = Path(os.path.expandvars(text.strip().strip('"'))).expanduser()
    if p.is_file() and p.suffix.lower() in {".tif", ".tiff"}:
        return p
    if p.is_dir():
        files = sorted([x for x in p.iterdir() if x.suffix.lower() in {".tif", ".tiff"}])
        return files[0] if files else None
    return None


def _stretch_to_uint8(arr: np.ndarray, nodata=None) -> np.ndarray:
    arr = arr.astype("float32", copy=False)
    mask = np.isfinite(arr)
    if nodata is not None:
        mask &= arr != nodata
    vals = arr[mask]
    if vals.size == 0:
        return np.zeros(arr.shape, dtype=np.uint8)
    lo, hi = np.percentile(vals, [2, 98])
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        lo, hi = float(vals.min()), float(vals.max())
    if hi <= lo:
        return np.zeros(arr.shape, dtype=np.uint8)
    out = (arr - lo) * (255.0 / (hi - lo))
    out = np.clip(out, 0, 255)
    out[~mask] = 0
    return out.astype(np.uint8)


@st.cache_data(show_spinner=False)
def prepare_ortho(path_text: str, mtime_ns: int, max_dim: int = 2600):
    """Reproyecta una vista ligera del GeoTIFF a EPSG:4326 para Folium."""
    src_path = Path(path_text)
    cache_key = hashlib.md5(f"{src_path}|{mtime_ns}|{max_dim}".encode("utf-8")).hexdigest()
    png_path = CACHE_DIR / f"ortho_{cache_key}.png"

    with rio_open(src_path) as src:
        if src.crs is None:
            raise ValueError("La ortoimagen no tiene sistema de coordenadas definido.")

        dst_crs = "EPSG:4326"
        dst_transform, dst_width, dst_height = calculate_default_transform(
            src.crs, dst_crs, src.width, src.height, *src.bounds
        )

        scale = max(dst_width, dst_height) / max_dim
        if scale > 1:
            dst_width = max(1, int(round(dst_width / scale)))
            dst_height = max(1, int(round(dst_height / scale)))
            west, south, east, north = transform_bounds(src.crs, dst_crs, *src.bounds, densify_pts=21)
            dst_transform = from_bounds(west, south, east, north, dst_width, dst_height)

        band_ids = [1, 2, 3] if src.count >= 3 else [1]
        dst_bands = []
        for b in band_ids:
            dst = np.zeros((dst_height, dst_width), dtype=np.float32)
            reproject(
                source=src.read(b),
                destination=dst,
                src_transform=src.transform,
                src_crs=src.crs,
                dst_transform=dst_transform,
                dst_crs=dst_crs,
                resampling=Resampling.bilinear,
                src_nodata=src.nodata,
                dst_nodata=0,
            )
            dst_bands.append(_stretch_to_uint8(dst, nodata=0))

        if len(dst_bands) == 1:
            rgb = np.dstack([dst_bands[0]] * 3)
        else:
            rgb = np.dstack(dst_bands[:3])

        if not png_path.exists():
            Image.fromarray(rgb, mode="RGB").save(png_path, optimize=True)

        west, south, east, north = array_bounds(dst_height, dst_width, dst_transform)
        bounds = [[south, west], [north, east]]
        return str(png_path), bounds, src.crs.to_string(), src.width, src.height


def folder_candidates(root: Path, sector_n: int, mzn: str, lote: str):
    sector_candidates = [
        root / f"SECTOR {sector_n}",
        root / f"SECTOR {sector_n:02d}",
        root / f"SECTOR {sector_n:03d}00",
    ]
    mzn_short = mzn[:3] if len(mzn) >= 3 else mzn
    lote_short = lote[-3:].zfill(3)

    for sec in sector_candidates:
        for mz in [sec / f"MZN {mzn}", sec / f"MZN {mzn_short}", sec / f"MANZANA {mzn}"]:
            for lo in [mz / f"LOTE {lote_short}", mz / f"LOTE {lote}"]:
                yield lo


def find_photos(photo_root_text: str, sector_n: int, mzn: str, lote: str):
    if not photo_root_text.strip():
        return None, []
    root = Path(os.path.expandvars(photo_root_text.strip().strip('"'))).expanduser()
    if not root.exists():
        return None, []

    for folder in folder_candidates(root, sector_n, mzn, lote):
        if folder.is_dir():
            photos = sorted(
                p for p in folder.iterdir()
                if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
            )
            return folder, photos
    return None, []


def lot_key(row) -> tuple[int, str, str]:
    return int(row["SECTOR_N"]), str(row["MZN"]), str(row["LOTE"])


def key_to_text(key: tuple[int, str, str]) -> str:
    return f"SECTOR {key[0]} / MZN {key[1]} / LOTE {key[2]}"


def feature_popup_html(row) -> str:
    values = [
        ("Sector", f"SECTOR {int(row['SECTOR_N'])}"),
        ("Manzana", str(row.get("MZN", ""))),
        ("Lote", str(row.get("LOTE", ""))),
        ("ID MZN", str(row.get("ID_MZN", ""))),
        ("Código lote", str(row.get("COD_LOTE", ""))),
    ]
    return "<br>".join(f"<b>{k}:</b> {v}" for k, v in values)


st.title("🗺️ Visor territorial de Ollantaytambo")
st.caption("Prototipo 1 · Sectores, manzanas y lotes + enlace preparado para ortoimagen y fotografías")

try:
    lotes, manzanas, sectores, lotes_wgs, manzanas_wgs, sectores_wgs = load_layers()
except Exception as exc:
    st.error(f"No se pudieron abrir las capas: {exc}")
    st.stop()

with st.sidebar:
    st.header("Búsqueda de lote")

    sector_nums = sorted(int(x) for x in lotes["SECTOR_N"].dropna().unique())
    default_sector = sector_nums.index(5) if 5 in sector_nums else 0
    sector_n = st.selectbox("Sector", sector_nums, index=default_sector, format_func=lambda n: f"SECTOR {n}")

    mzn_options = sorted(lotes.loc[lotes["SECTOR_N"] == sector_n, "MZN"].dropna().unique())
    default_mzn = mzn_options.index("00600") if "00600" in mzn_options else 0
    mzn = st.selectbox("Manzana", mzn_options, index=default_mzn)

    lote_options = sorted(
        lotes.loc[(lotes["SECTOR_N"] == sector_n) & (lotes["MZN"] == mzn), "LOTE"].dropna().unique()
    )
    default_lote = lote_options.index("004") if "004" in lote_options else 0
    lote = st.selectbox("Lote", lote_options, index=default_lote)

    filter_key = (sector_n, str(mzn), str(lote))
    if "active_key" not in st.session_state:
        st.session_state.active_key = filter_key
    if st.button("🎯 Ir al lote seleccionado", use_container_width=True):
        st.session_state.active_key = filter_key

    st.divider()
    st.header("Capas")
    show_sectors = st.checkbox("Sectores", value=True)
    show_manzanas = st.checkbox("Manzanas", value=True)
    show_lotes = st.checkbox("Lotes", value=True)

    st.divider()
    st.header("Ortoimagen")
    ortho_input = st.text_input(
        "Ruta del .TIF o de su carpeta",
        value=str(DEFAULT_ORTHO_DIR),
        help="Puedes pegar una ruta de Windows, por ejemplo D:\\ORTOFOTO\\ortofoto.tif",
    )
    ortho_opacity = st.slider("Transparencia de ortoimagen", 0.2, 1.0, 0.85, 0.05)

    st.divider()
    st.header("Fotografías")
    photo_root = st.text_input(
        "Ruta de BASE GRAFICA",
        value=str(DEFAULT_PHOTO_ROOT),
        help="La carpeta debe contener SECTOR 1, SECTOR 2, ...",
    )

# Resumen de las capas
c1, c2, c3, c4 = st.columns(4)
c1.metric("Lotes", f"{len(lotes):,}")
c2.metric("Manzanas", f"{len(manzanas):,}")
c3.metric("Sectores", f"{lotes['SECTOR_N'].nunique()}")
c4.metric("CRS original", str(lotes.crs))

active_key = tuple(st.session_state.active_key)
active_mask = (
    (lotes_wgs["SECTOR_N"] == active_key[0])
    & (lotes_wgs["MZN"] == active_key[1])
    & (lotes_wgs["LOTE"] == active_key[2])
)
active = lotes_wgs.loc[active_mask]
if active.empty:
    active_key = filter_key
    st.session_state.active_key = filter_key
    active_mask = (
        (lotes_wgs["SECTOR_N"] == active_key[0])
        & (lotes_wgs["MZN"] == active_key[1])
        & (lotes_wgs["LOTE"] == active_key[2])
    )
    active = lotes_wgs.loc[active_mask]

# Centro y zoom del mapa: priorizar lote activo.
if not active.empty:
    minx, miny, maxx, maxy = active.total_bounds
else:
    minx, miny, maxx, maxy = lotes_wgs.total_bounds
center = [(miny + maxy) / 2, (minx + maxx) / 2]

m = folium.Map(location=center, zoom_start=18, control_scale=True, tiles=None)
folium.TileLayer("OpenStreetMap", name="OpenStreetMap", show=False).add_to(m)
folium.TileLayer("CartoDB positron", name="Mapa claro", show=True).add_to(m)

# Ortoimagen opcional
ortho_path = resolve_ortho_path(ortho_input)
if ortho_path:
    try:
        stat = ortho_path.stat()
        with st.spinner("Preparando vista ligera de la ortoimagen..."):
            png_path, ortho_bounds, ortho_crs, ow, oh = prepare_ortho(
                str(ortho_path), stat.st_mtime_ns
            )
        ImageOverlay(
            image=png_path,
            bounds=ortho_bounds,
            name="Ortoimagen",
            opacity=ortho_opacity,
            interactive=False,
            cross_origin=False,
            zindex=1,
        ).add_to(m)
        ortho_status = f"Ortoimagen: {ortho_path.name} · {ortho_crs} · {ow}×{oh}px"
    except Exception as exc:
        ortho_status = f"No se pudo cargar la ortoimagen: {exc}"
else:
    ortho_status = "Ortoimagen aún no vinculada."

if show_sectors:
    folium.GeoJson(
        sectores_wgs,
        name="Sectores",
        style_function=lambda f: {
            "color": "#7030a0",
            "weight": 3,
            "fillOpacity": 0.02,
        },
        tooltip=folium.GeoJsonTooltip(fields=["SECTORES"], aliases=["Sector:"]),
    ).add_to(m)

if show_manzanas:
    folium.GeoJson(
        manzanas_wgs,
        name="Manzanas",
        style_function=lambda f: {
            "color": "#d97706",
            "weight": 1.5,
            "fillOpacity": 0.01,
        },
        tooltip=folium.GeoJsonTooltip(
            fields=["SECTOR_TXT", "MZN"],
            aliases=["Sector:", "Manzana:"],
        ),
    ).add_to(m)

if show_lotes:
    lotes_map = lotes_wgs.copy()
    # Folium serializa mejor un subconjunto de campos.
    keep = [
        c for c in ["SECTOR_N", "SECTOR_TXT", "MZN", "LOTE", "ID_MZN", "COD_LOTE", "geometry"]
        if c in lotes_map.columns
    ]
    lotes_map = lotes_map[keep]
    folium.GeoJson(
        lotes_map,
        name="Lotes",
        style_function=lambda f: {
            "color": "#2563eb",
            "weight": 1.0,
            "fillColor": "#60a5fa",
            "fillOpacity": 0.06,
        },
        highlight_function=lambda f: {
            "color": "#111827",
            "weight": 3,
            "fillOpacity": 0.18,
        },
        tooltip=folium.GeoJsonTooltip(
            fields=["SECTOR_TXT", "MZN", "LOTE"],
            aliases=["Sector:", "Manzana:", "Lote:"],
            sticky=True,
        ),
    ).add_to(m)

# Resaltar lote activo
if not active.empty:
    folium.GeoJson(
        active,
        name="Lote seleccionado",
        style_function=lambda f: {
            "color": "#dc2626",
            "weight": 4,
            "fillColor": "#fbbf24",
            "fillOpacity": 0.35,
        },
        tooltip=key_to_text(active_key),
    ).add_to(m)
    minx, miny, maxx, maxy = active.total_bounds
    m.fit_bounds([[miny, minx], [maxy, maxx]], padding=(35, 35), max_zoom=20)

folium.LayerControl(collapsed=False).add_to(m)

st.info(ortho_status)
st.caption("Puedes hacer clic dentro de un lote para seleccionarlo. También puedes usar los filtros de la izquierda.")
map_state = st_folium(
    m,
    height=650,
    use_container_width=True,
    returned_objects=["last_clicked"],
    key="mapa_ollanta",
)

# Identificar lote por clic, mediante punto-en-polígono.
last_clicked = map_state.get("last_clicked") if map_state else None
if last_clicked and "lat" in last_clicked and "lng" in last_clicked:
    sig = (round(float(last_clicked["lat"]), 7), round(float(last_clicked["lng"]), 7))
    if sig != st.session_state.get("_last_click_sig"):
        st.session_state._last_click_sig = sig
        pt = Point(float(last_clicked["lng"]), float(last_clicked["lat"]))
        # Primero usar índice espacial por bbox y luego covers para exactitud.
        candidates_idx = list(lotes_wgs.sindex.query(pt, predicate="intersects"))
        if candidates_idx:
            candidates = lotes_wgs.iloc[candidates_idx]
            hit = candidates[candidates.geometry.apply(lambda geom: geom.covers(pt))]
            if not hit.empty:
                clicked_key = lot_key(hit.iloc[0])
                if clicked_key != tuple(st.session_state.active_key):
                    st.session_state.active_key = clicked_key
                    st.rerun()

# Panel de información del lote activo
active_key = tuple(st.session_state.active_key)
active_orig = lotes.loc[
    (lotes["SECTOR_N"] == active_key[0])
    & (lotes["MZN"] == active_key[1])
    & (lotes["LOTE"] == active_key[2])
]

st.subheader(f"Información del lote · {key_to_text(active_key)}")
left, right = st.columns([1, 1.35], gap="large")

with left:
    if active_orig.empty:
        st.warning("No se encontró el lote seleccionado en la tabla.")
    else:
        row = active_orig.iloc[0]
        attrs = {
            str(k): ("" if v is None else str(v))
            for k, v in row.drop(labels=["geometry"]).items()
        }
        # Campos principales arriba.
        p1, p2, p3 = st.columns(3)
        p1.metric("Sector", f"{active_key[0]}")
        p2.metric("Manzana", active_key[1])
        p3.metric("Lote", active_key[2])
        st.dataframe(
            {"Campo": list(attrs.keys()), "Valor": list(attrs.values())},
            hide_index=True,
            use_container_width=True,
        )

with right:
    folder, photos = find_photos(photo_root, active_key[0], active_key[1], active_key[2])
    st.markdown("#### Fotografías")
    if photos:
        st.success(f"{len(photos)} fotografía(s) encontrada(s) en: {folder}")
        cols = st.columns(2)
        for i, photo in enumerate(photos):
            with cols[i % 2]:
                st.image(str(photo), caption=photo.name, use_container_width=True)
    else:
        expected = Path(photo_root) / f"SECTOR {active_key[0]}" / f"MZN {active_key[1]}" / f"LOTE {active_key[2]}"
        st.warning("Aún no se encontraron fotografías para este lote.")
        st.code(str(expected), language=None)

st.divider()
st.caption(
    "Relación usada: SECT 00500 → SECTOR 5 · MZN 00600 → MZN 00600 · LOTE 004 → LOTE 004. "
    "El visor conserva el CRS original de las capas y reproyecta una copia a EPSG:4326 solo para la visualización web."
)
