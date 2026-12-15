"""Tính mức POC/VAH/VAL tuần và tháng cho nhiều hợp đồng, ghi JSON + PNG vào thư mục out/.

Chạy:      python run_levels.py
Tùy chọn:  python run_levels.py --symbols NQ ES NKD --out out
           python run_levels.py --cfd NQ=24890 ES=7140      (dịch mức sang giá CFD hiện tại)

- Futures CME trên Yahoo (ES, NQ, YM, RTY, NKD, NIY): volume thật, tải tự động (cần: pip install yfinance).
- KOSPI: chỉ số cash ^KS11, Yahoo có volume thật.
- FDAX, FESX, CAC40, IBEX35, FTSEMIB, Z, HSI, SPI: Yahoo chỉ có chỉ số cash (^GDAXI, ^STOXX50E, ^FCHI,
  ^IBEX, FTSEMIB.MI, ^FTSE, ^HSI, ^AXJO) và volume = 0,
  nên dùng profile TPO (thời gian tại giá). Mức giá là của chỉ số cash, không phải futures.
- HSCEI (CHINAH), HSTECH (HKTECH): chỉ số cash ^HSCE, HSTECH.HK, volume = 0 nên dùng TPO.
- CSI300 (CHINA300): chỉ số cash 000300.SS, có volume thật.
- A50 (CHINA50): Yahoo không có intraday của chỉ số, dùng ETF 2823.HK (volume thật, giá tính bằng HKD
  của ETF). JSON có thêm poc_rel/vah_rel/val_rel: mức CFD = *_rel x giá CHINA50 hiện tại.
  Hoặc chạy --cfd A50=<giá CHINA50> để quy đổi thẳng toàn bộ profile sang đơn vị CFD.
- File data/<MÃ>.csv hoặc .parquet (cột time,open,high,low,close,volume hoặc time,price,size cho tick,
  giờ UTC) luôn được ưu tiên và tính volume profile.
- MFI(14) khung D1: khối "mfi" trong levels_latest.json và ảnh out/<MÃ>_mfi.png. Mã TPO dùng volume
  của ETF tương ứng (xem MFI_SOURCES trong amt_profile/mfi.py).
- Nến D1 60 phiên: khối "ohlc" trong levels_latest.json, dựng từ chính nến 1h của profile tháng (cùng mã,
  cùng thang giá với POC/VAH/VAL). week/month có thêm start/end, và prev_week là tuần hoàn tất trước đó.
- Nến H4 120 nến: khối "ohlc_h4" (cùng nến 1h đó, gộp 4 giờ theo giờ sàn, mốc từ giờ chuyển phiên),
  khối "mfi_h4" (MFI(14) trên nến H4, cùng nguồn volume với MFI D1) và ảnh out/<MÃ>_h4.png (nến H4 +
  vùng giá trị của từng tuần, POC/VAH/VAL tuần tham chiếu kéo sang phải, panel MFI H4 và phân kỳ).
Kết quả: out/<MÃ>_week.json, out/<MÃ>_month.json, out/<MÃ>_week.png, out/<MÃ>_mfi.png, out/<MÃ>_h4.png và out/levels_latest.json gộp tất cả.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from amt_profile import daily_bars, load_csv, load_yfinance, preset, profiles_by_period, summary
from amt_profile.data import basis, yf_type
from amt_profile.mfi import (MFI_SOURCES, N_SERIES, N_SERIES_H4, PERIOD, drop_unclosed, empty_block,
                              h4_volume_problem, load_daily_yf, mfi_block, mfi_h4_block, volume_problem)
from amt_profile.ohlc import h4_bars, h4_closed, ohlc_block, ohlc_h4_block
from amt_profile.plot import plot_h4, plot_mfi, plot_profiles

DEFAULT_SYMBOLS = ["NQ", "ES", "NKD", "YM", "RTY", "FDAX", "FESX", "CAC40", "IBEX35", "FTSEMIB", "Z", "HSI", "SPI", "KOSPI",
                   "A50", "HSCEI", "HSTECH", "CSI300"]


def find_local(symbol: str, data_dir: Path):
    for ext in (".parquet", ".csv"):
        f = data_dir / f"{symbol}{ext}"
        if f.exists():
            return f
    return None


def _rescale(bars, k: float):
    b = bars.copy()
    cols = [c for c in ("open", "high", "low", "close", "price") if c in b.columns]
    b[cols] = b[cols] * k
    return b


def session_close(symbol: str) -> tuple[str, str]:
    """(exchange tz, session close HH:MM) used to drop a D1 bar whose session is still open."""
    cands = MFI_SOURCES.get(symbol)
    if cands:  # same exchange as the profile ticker (proxies are listed on the index's own exchange)
        return cands[0][2], cands[0][3]
    p = preset(symbol)
    return p.get("tz", "UTC"), (p.get("rth") or (None, "23:59"))[1]


def _date(x) -> str | None:
    return None if x is None else str(pd.Timestamp(x).date())


def _levels(prof, shift: float) -> dict:
    return {"period": prof.label, "start": _date(prof.start), "end": _date(prof.end),
            **{k: round(getattr(prof, k) + shift, 2) for k in ("poc", "vah", "val")}}


def run_ohlc(symbol: str, daily, source: str, levels_in: str, shift: float, scale: float) -> dict:
    """D1 candles from the same bars as the monthly profile. Never raises: problems go to {"error"}."""
    try:
        label = f"{source} D1 from {'1h' if source.startswith('yfinance:') else 'bars'}"
        if yf_type(preset(symbol)) == "etf":
            label += " (ETF price, HKD)" if scale == 1.0 else f" (ETF price x cfd_scale {round(scale, 6)})"
        if shift:
            label += f" + cfd_shift {round(shift, 2)}"
        tz, close = session_close(symbol)
        block = ohlc_block(daily, label, levels_in, tz, close, shift=shift)
        if not block["bars"]:
            return {"error": f"{label}: no closed D1 bars"}
        return block
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"}


def run_ohlc_h4(symbol: str, bars, source: str, levels_in: str, shift: float, scale: float) -> dict:
    """H4 candles from the same 1h bars as the monthly profile (and the D1 block).
    Never raises: problems go to {"error"}."""
    try:
        p = preset(symbol)
        label = f"{source} H4 from {'1h' if source.startswith('yfinance:') else 'bars'}"
        if yf_type(p) == "etf":
            label += " (ETF price, HKD)" if scale == 1.0 else f" (ETF price x cfd_scale {round(scale, 6)})"
        if shift:
            label += f" + cfd_shift {round(shift, 2)}"
        close_tz, close = session_close(symbol)
        block = ohlc_h4_block(bars, label, levels_in, p.get("tz", "UTC"), p.get("roll_hour", 0.0),
                              close_tz, close, shift=shift)
        if not block["bars"]:
            return {"error": f"{label}: no closed H4 bars"}
        return block
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"}


def _mfi_from_h4(bars, label: str, tz: str, roll: float, close_tz: str, close: str):
    """Intraday bars -> closed H4 bars -> mfi_h4 block, or (None, reason) if the volume is unusable."""
    h4 = h4_bars(bars, tz, roll)
    h4 = h4[h4_closed(h4, tz, close_tz, close)]
    if len(h4) < PERIOD + N_SERIES_H4:
        return None, f"{label}: only {len(h4)} closed H4 bars"
    bad = h4_volume_problem(h4)
    if bad:
        return None, f"{label}: {bad}"
    return mfi_h4_block(h4, label), None


def run_mfi_h4(symbol: str, data_dir: Path, own_bars=None) -> dict:
    """MFI(14) on H4 bars. Same volume sources as the D1 MFI (MFI_SOURCES), H4 built from 1h bars of
    the source ticker with the profile's tz / session roll, so the candles line up with ohlc_h4.
    ``own_bars``: the profile's own (unscaled) 1h bars, reused when the source is the profile ticker.
    Never raises: problems go to block["error"]."""
    p = preset(symbol)
    tz, roll = p.get("tz", "UTC"), p.get("roll_hour", 0.0)
    errors, tried = [], None
    try:
        cands = MFI_SOURCES.get(symbol, [])
        local = find_local(symbol, data_dir)
        if local:
            ctz, close = session_close(symbol)
            tried = f"file:{local.name} H4 from bars"
            block, err = _mfi_from_h4(load_csv(str(local), tz="UTC"), tried, tz, roll, ctz, close)
            if block is not None:
                return block
            errors.append(err)
        elif not cands:
            errors.append(f"no MFI volume source configured for {symbol}")
        for ticker, kind, ctz, close in ([] if local else cands):
            label = f"yfinance:{ticker} H4 from 1h" + (" (ETF proxy)" if kind == "etf proxy" else "")
            tried = tried or label
            try:
                own = own_bars is not None and ticker == p.get("yf")
                bars = own_bars if own else load_yfinance(ticker, "1h")
                block, err = _mfi_from_h4(bars, label, tz, roll, ctz, close)
            except Exception as e:  # network / empty download: try the next ticker
                block, err = None, f"{label}: {e}"
            if block is not None:
                return block
            errors.append(err)
        return empty_block(tried, "; ".join(errors), timeframe="H4")
    except Exception as e:
        return empty_block(tried, f"{type(e).__name__}: {e}", timeframe="H4")


def plot_h4_image(symbol: str, result: dict, week_profs, week_shift: float, out: Path) -> None:
    """<MÃ>_h4.png: H4 candles + weekly value areas, MFI(14) H4 panel. Errors go to ohlc_h4.error."""
    block = result.get("ohlc_h4") or {}
    if not block.get("bars"):
        return
    try:
        p = preset(symbol)
        weeks = [{**_levels(w, week_shift), "complete": w.complete} for w in week_profs]
        done = [w for w in weeks if w["complete"]]
        plot_h4(block, weeks, ref=done[-1] if done else None, mfi=result.get("mfi_h4"),
                path=str(out / f"{symbol}_h4.png"),
                title=f"{symbol} ({p.get('cfd')})  H4  |  value area tuần  |  {block['source']}  |  "
                      + (f"nến 1h cuối {block['forming']['last']} ({block['tz']}), nến H4 cuối đang chạy"
                       if block.get("forming") else f"đến {block['bars'][-1]['t']} ({block['tz']})"))
    except Exception as e:  # a failed image must not drop the candles
        block["error"] = f"plot: {e}"


def run_symbol(symbol: str, data_dir: Path, out: Path, cfd_price: float | None) -> dict:
    p = preset(symbol)
    common = dict(tick=p.get("tick"), tz=p.get("tz", "UTC"), roll_hour=p.get("roll_hour", 0.0))
    local = find_local(symbol, data_dir)
    if local:
        bars_w = bars_m = load_csv(str(local), tz="UTC")
        source = f"file:{local.name}"
        kind, src_type = "volume", "futures"
    elif p.get("yf"):
        bars_w = load_yfinance(symbol, "30m")   # ~60 ngày cho profile tuần
        bars_m = load_yfinance(symbol, "1h")    # ~2 năm cho profile tháng
        source = f"yfinance:{p['yf']}"
        kind, src_type = p.get("yf_kind", "volume"), yf_type(p)
    else:
        raise RuntimeError(f"không có dữ liệu cho {symbol}: đặt file {data_dir}/{symbol}.csv")
    raw_m = bars_m   # before any ETF -> CFD rescale (MFI H4 uses the ticker's own prices)

    scale = 1.0
    if src_type == "etf":
        etf_close = float(bars_w["close"].dropna().iloc[-1])
        if cfd_price:
            # An ETF trades at a fraction of the index, so map it to the CFD by ratio, not by basis.
            scale = cfd_price / etf_close
            bars_w, bars_m = (_rescale(b, scale) for b in (bars_w, bars_m))
            cfd_price, src_type = None, "cfd"
            common["tick"] = None
    result = {"symbol": symbol, "cfd": p.get("cfd"), "source": source, "kind": kind}
    for by, bars in (("week", bars_w), ("month", bars_m)):
        profs = profiles_by_period(bars, by=by, kind=kind, **common)
        daily = daily_bars(bars, common["tz"], common["roll_hour"])
        shift = basis(float(daily["close"].iloc[-1]), cfd_price) if cfd_price else 0.0
        snap = summary(profs, daily)
        payload = {
            "symbol": symbol, "cfd": p.get("cfd"), "by": by, "source": source, "kind": kind,
            "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "cfd_shift": shift, "summary": snap,
            "profiles": [(x.shifted(shift) if shift else x).to_dict() for x in profs[-6:]],
        }
        (out / f"{symbol}_{by}.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str),
                                                 encoding="utf-8")
        if by == "week":
            plot_profiles(profs, daily, last=5, title=f"{symbol} weekly {'TPO' if kind == 'tpo' else 'volume'} profile",
                          path=str(out / f"{symbol}_week.png"), cfd_shift=shift)
        ref = snap.get("reference") or {}
        result[by] = {k: (round(ref[k] + shift, 2) if k in ("poc", "vah", "val") and k in ref else ref.get(k))
                      for k in ("period", "poc", "vah", "val", "shape", "migration", "high_quality", "low_quality")}
        result[by].update({"regime": snap.get("regime"), "position": (snap.get("position") or {}).get("pos"),
                           "acceptance": snap.get("acceptance"), "failed_auction_today": snap.get("failed_auction_today")})
        done = [x for x in profs if x.complete]
        # first / last trading day of the reference period, for shading the value area on a chart
        result[by].update(start=_date(ref.get("start")), end=_date(ref.get("end")))
        if by == "week":
            result["prev_week"] = _levels(done[-2], shift) if len(done) > 1 else None
            week_profs, week_shift = profs[-12:], shift
    result["last_date"] = snap.get("last_date")
    result["last_close_futures"] = snap.get("last_close")
    result["cfd_shift"] = round(shift, 2)
    if shift and snap.get("last_close") is not None:
        result["last_close_cfd"] = round(snap["last_close"] + shift, 2)
    result["levels_in"] = "cfd" if shift else src_type
    if scale != 1.0:
        result["cfd_scale"] = round(scale, 6)
    if src_type == "etf":
        # Levels stay in ETF units; *_rel = level / last ETF close, so CFD level = *_rel x CFD price.
        for by in ("week", "month"):
            for k in ("poc", "vah", "val"):
                if result[by].get(k) is not None:
                    result[by][f"{k}_rel"] = round(result[by][k] / etf_close, 5)
        if result.get("prev_week"):
            for k in ("poc", "vah", "val"):
                result["prev_week"][f"{k}_rel"] = round(result["prev_week"][k] / etf_close, 5)
    # `daily` / `shift` are the monthly (1h) ones: the same series as last_close_futures
    result["ohlc"] = run_ohlc(symbol, daily, source, result["levels_in"], shift, scale)
    result["ohlc_h4"] = run_ohlc_h4(symbol, bars_m, source, result["levels_in"], shift, scale)
    result["mfi_h4"] = run_mfi_h4(symbol, data_dir, None if local else raw_m)
    plot_h4_image(symbol, result, week_profs, week_shift, out)
    return result


def _mfi_from_daily(daily, label: str, tz: str, close: str):
    """Closed D1 bars -> mfi block, or (None, reason) if the volume is unusable."""
    daily = drop_unclosed(daily, tz, close)
    if len(daily) < PERIOD + N_SERIES:
        return None, f"{label}: only {len(daily)} closed D1 sessions"
    bad = volume_problem(daily)
    if bad:
        return None, f"{label}: {bad}"
    return mfi_block(daily, label), None


def _daily_from_1h(ticker: str, tz: str, roll_hour: float):
    """D1 bars aggregated from Yahoo 1h bars of the same ticker (for tickers whose 1d history is broken)."""
    return daily_bars(load_yfinance(ticker, "1h"), tz, roll_hour)


def run_mfi(symbol: str, data_dir: Path, out: Path) -> dict:
    """MFI(14) D1 block for one symbol. Never raises: problems go to block["error"]."""
    p = preset(symbol)
    errors, tried = [], None
    try:
        cands = MFI_SOURCES.get(symbol, [])
        local = find_local(symbol, data_dir)
        if local:
            # The AMT levels use this file, so the MFI does too (daily bars built from it).
            tz = cands[0][2] if cands else p.get("tz", "UTC")
            close = cands[0][3] if cands else ((p.get("rth") or (None, "16:00"))[1])
            daily = daily_bars(load_csv(str(local), tz="UTC"), p.get("tz", "UTC"), p.get("roll_hour", 0.0))
            tried = f"file:{local.name}"
            block, err = _mfi_from_daily(daily, tried, tz, close)
            if block is None:
                errors.append(err)
            else:
                cands = []
        else:
            block = None
        if block is None and not cands and not errors:
            errors.append(f"no MFI volume source configured for {symbol}")
        for ticker, kind, tz, close in cands:
            label = f"yfinance:{ticker}" + (" (ETF proxy)" if kind == "etf proxy" else "")
            tried = tried or label
            roll = p.get("roll_hour", 0.0) if ticker == p.get("yf") else 0.0
            for how in ("1d", "1h"):
                lab = label if how == "1d" else f"{label} D1 from 1h"
                try:
                    daily = load_daily_yf(ticker) if how == "1d" else _daily_from_1h(ticker, tz, roll)
                    block, err = _mfi_from_daily(daily, lab, tz, close)
                except Exception as e:  # network / empty download: try the next way / ticker
                    block, err = None, f"{lab}: {e}"
                if block is not None:
                    break
                errors.append(err)
            if block is not None:
                break
        if block is None:
            return empty_block(tried, "; ".join(errors))
    except Exception as e:
        return empty_block(tried, f"{type(e).__name__}: {e}")
    if not block["series"]:
        return block
    try:
        plot_mfi(block, path=str(out / f"{symbol}_mfi.png"),
                 title=f"{symbol} ({p.get('cfd')})  MFI({block['period']}) D1  |  {block['source']}  |  "
                       f"đến {block['last_date']}")
    except Exception as e:  # a failed image must not drop the numbers
        block["error"] = "; ".join(x for x in (block.get("error"), f"plot: {e}") if x)
    return block


_BAR = re.compile(r'\{\n(?:\s+"t": "[^"\n]*",\n)?\s+"d": "[^"\n]*",\n\s+"o": [^\n]*\n(?:\s+"[hlcv]": [^\n]*\n){4}(?:\s+"last": [^\n]*\n)?\s+\}')


_POINT = re.compile(r'\{\n(?:\s+"t": "[^"\n]*",\n)?\s+"d": "[^"\n]*",\n\s+"mfi": [^\n]*\n\s+"c": [^\n]*\n(?:\s+"v": [^\n]*\n)?(?:\s+"(?:p|confirm_d|confirm_t)": [^\n]*\n)*\s+\}')


def dump_levels(combined: dict) -> str:
    """Indented JSON, with each ohlc / ohlc_h4 bar and each MFI point on one line (readable, much smaller)."""
    text = json.dumps(combined, ensure_ascii=False, indent=2, default=str)
    one = lambda m: json.dumps(json.loads(m.group(0)), ensure_ascii=False)
    return _POINT.sub(one, _BAR.sub(one, text))


def _div_text(block: dict) -> str:
    """'  phân kỳ bullish 20/11 16:00 (xác nhận 21/11 08:00) -> ...' for the console, '' if none."""
    dp = block.get("divergence_points") or []
    if not block.get("divergence") or len(dp) != 2:
        return ""
    when = lambda p, k="": p.get(f"{k}t") or p.get(f"{k}d")
    pts = " -> ".join(f"{when(p)} @ {p.get('p')} (xác nhận {when(p, 'confirm_')})" for p in dp)
    return f"  phân kỳ {block['divergence']}: {pts}"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbols", nargs="+", default=DEFAULT_SYMBOLS)
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="out")
    ap.add_argument("--cfd", nargs="*", default=[], help="MÃ=giá CFD, ví dụ NQ=24890")
    a = ap.parse_args(argv)
    out, data_dir = Path(a.out), Path(a.data)
    out.mkdir(parents=True, exist_ok=True)
    cfd = {k.upper(): float(v) for k, v in (x.split("=") for x in a.cfd)}

    combined = {"generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "symbols": {}}
    ok = 0
    for s in a.symbols:
        s = s.upper()
        try:
            r = run_symbol(s, data_dir, out, cfd.get(s))
            combined["symbols"][s] = r
            ok += 1
            w = r["week"]
            print(f"{s:5s} tuần {w['period']}: POC {w['poc']}  VAH {w['vah']}  VAL {w['val']}  "
                  f"| giá {w['position']} | {w['regime']}")
        except Exception as e:  # keep going with the other symbols
            combined["symbols"][s] = {"error": str(e), "ohlc": {"error": f"no data: {e}"},
                                      "ohlc_h4": {"error": f"no data: {e}"},
                                      "mfi_h4": empty_block(None, f"no data: {e}", timeframe="H4")}
            print(f"{s:5s} LỖI: {e}", file=sys.stderr)
            if not isinstance(e, RuntimeError):
                traceback.print_exc(limit=2)
        o = combined["symbols"][s].get("ohlc") or {}
        if "error" in o:
            print(f"{'':5s} OHLC LỖI: {o['error']}", file=sys.stderr)
        o4 = combined["symbols"][s].get("ohlc_h4") or {}
        if "error" in o4:
            print(f"{'':5s} OHLC H4 LỖI: {o4['error']}", file=sys.stderr)
        mfi = run_mfi(s, data_dir, out)
        combined["symbols"][s]["mfi"] = mfi
        print(f"{'':5s} MFI {mfi['value']} ({mfi['zone']}, {mfi['last_date']}) {mfi['source']}"
              + _div_text(mfi)
              + (f"  LỖI: {mfi['error']}" if mfi["error"] else ""))
        m4 = combined["symbols"][s].get("mfi_h4") or {}
        print(f"{'':5s} MFI H4 {m4.get('value')} ({m4.get('zone')}, {m4.get('last_time')}) {m4.get('source')}"
              + _div_text(m4)
              + (f"  LỖI: {m4['error']}" if m4.get("error") else ""))
    (out / "levels_latest.json").write_text(dump_levels(combined), encoding="utf-8")
    print(f"\nĐã ghi {out.resolve()}/levels_latest.json ({ok}/{len(a.symbols)} mã thành công)")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
