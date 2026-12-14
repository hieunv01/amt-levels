# amt_profile

Module Python tính **volume profile** và **TPO (Market Profile)** theo ngày, tuần hoặc tháng cho hợp đồng tương lai chỉ số. Từ đó module đọc tín hiệu theo **thuyết đấu giá thị trường (AMT)**:

- POC, VAH, VAL (vùng giá trị 70% theo cách tính của CBOT), HVN/LVN và hình dạng profile (D, P, b, B, elongated)
- Vị trí giá so với vùng giá trị: trên (đắt), trong (công bằng), dưới (rẻ)
- Giá trị dịch chuyển giữa hai kỳ (7 trường hợp của Dalton) và trạng thái cân bằng/mất cân bằng
- Chấp nhận (nhiều phiên đóng cửa ngoài vùng giá trị) hay bác bỏ
- Failed auction (thủng VAH/VAL rồi đóng cửa quay lại, tức false breakout)
- Chất lượng đỉnh/đáy theo TPO: poor (phẳng, chưa xong) hay excess (có đuôi, đã bị từ chối)
- Bộ feature hằng ngày **không look-ahead** để đưa vào meta-labeling hoặc regime classifier

```
pip install -e .            # numpy, pandas, matplotlib
pip install -e ".[yfinance]"   # nếu muốn tải dữ liệu Yahoo
pip install -e ".[mt5]"        # nếu lấy dữ liệu từ MetaTrader 5 (Windows)
pytest -q                      # 59 test, dữ liệu tổng hợp, không cần mạng
```

## Chạy nhanh bằng dòng lệnh

```bash
# NQ: profile tuần từ nến 30 phút của Yahoo, dịch mức giá sang CFD USTEC đang ở 24890
python -m amt_profile --source yfinance --symbol NQ --by week --cfd-price 24890 \
       --json nq_week.json --plot nq_week.png

# NQ: profile tháng (tự dùng nến 1h, khoảng 2 năm)
python -m amt_profile --source yfinance --symbol NQ --by month --last 6

# FDAX: file CSV nến 1 phút của bạn, chỉ phiên ngày, profile tháng
python -m amt_profile --source csv --file fdax_1m.csv --file-tz Europe/Berlin --symbol FDAX --by month --rth

# Dữ liệu tick (cột price,size) từ pipeline footprint: profile chính xác
python -m amt_profile --source csv --file nkd_ticks.parquet --symbol NKD --by week

# TPO (thời gian tại giá) thay vì volume, từ nến 30 phút
python -m amt_profile --source csv --file es_30m.csv --symbol ES --by week --kind tpo

# Từ MT5 (CFD của broker): chỉ có tick volume, xem phần cảnh báo
python -m amt_profile --source mt5 --symbol DE40 --interval M5 --count 60000 --by week
```

Đầu ra (ví dụ trên dữ liệu tổng hợp):

```
FDAX volume profile by week  row=2.0  tz=Europe/Berlin roll=0  levels shifted by +206.62 to CFD
               period done      POC      VAH      VAL     high      low shape migration    hiQ    loQ
2026-11-02/2026-11-08  yes 25183.62 25224.62 25154.62 25275.44 25101.54     D     lower normal excess
2026-11-09/2026-11-15  dev 25049.62 25106.62 25032.62 25175.39 24975.23     D     lower   poor excess

regime: imbalance_down | last close 25010.0 (CFD) is below last completed value (POC dist -1.56 ATR)
| outside run: 6 below (accepted) | failed auction today: None
```

- `done = dev`: kỳ đang hình thành (developing). Tín hiệu luôn so với **kỳ gần nhất đã hoàn tất**.
- `--json` ghi toàn bộ mức giá cùng phần tóm tắt, `--csv` ghi bảng, `--plot` vẽ PNG.

## Chạy tự động mỗi ngày

`run_levels.py` tính profile tuần và tháng cho nhiều mã (mặc định NQ, ES, NKD, YM, RTY, FDAX, FESX, Z, HSI, SPI, KOSPI, A50, HSCEI, HSTECH, CSI300) rồi ghi vào `out/`: file `<MÃ>_week.json`, `<MÃ>_month.json`, ảnh `<MÃ>_week.png`, ảnh `<MÃ>_mfi.png`, ảnh `<MÃ>_h4.png`, và `levels_latest.json` gộp tất cả (kèm khối `mfi`, `ohlc`, `ohlc_h4` và `mfi_h4`, xem mục [MFI(14) khung D1](#mfi14-khung-d1), [Nến D1 và khoảng thời gian vùng giá trị](#nến-d1-và-khoảng-thời-gian-vùng-giá-trị) và [Nến H4 và chart H4](#nến-h4-và-chart-h4)). Log ghi ở `out/run.log`.

**Windows**: mở PowerShell trong thư mục module và chạy một lần:
```powershell
powershell -ExecutionPolicy Bypass -File setup_windows.ps1
```
Script sẽ tạo `.venv`, cài thư viện, chạy thử, rồi đăng ký task "AMT Levels" trong Task Scheduler. Task chạy lúc 05:10, 14:10 và 18:10 từ thứ Hai đến thứ Sáu, có đánh thức máy nếu đang ngủ và chạy bù nếu lỡ giờ vì máy tắt. Muốn chạy tay: `Start-ScheduledTask -TaskName 'AMT Levels'`.

**macOS / Linux**:
```bash
bash setup_unix.sh
```
Script thêm 3 dòng cron (đánh dấu `# amt_levels`), giữ nguyên các dòng cron khác, chạy lại cũng không bị trùng. Lưu ý: cron không đánh thức máy đang ngủ.

Muốn đổi giờ hoặc danh sách mã: sửa `$times` trong `setup_windows.ps1` (hoặc `TIMES` trong `setup_unix.sh`), hoặc thêm tham số vào `run_levels.bat`/`run_levels.sh`, ví dụ `--symbols NQ ES NKD FDAX`. Mã không có trên Yahoo thì đặt file `data/<MÃ>.csv`.

Nguồn dữ liệu Yahoo theo từng mã (cột `kind` và `levels_in` trong JSON cho biết đang dùng loại nào):

| Mã | CFD | Yahoo | Profile |
|---|---|---|---|
| ES, NQ, YM, RTY, NKD | US500, USTEC, US30, US2000, JP225 | futures CME (`ES=F`…) | volume thật |
| KOSPI, CSI300 | KOSPI, CHINA300 | `^KS11`, `000300.SS` (cash) | volume thật |
| FDAX, FESX, Z, HSI, SPI | DE40, STOXX50, UK100, HK50, AUS200 | `^GDAXI`, `^STOXX50E`, `^FTSE`, `^HSI`, `^AXJO` (cash) | TPO, vì Yahoo trả volume = 0 |
| CAC40, IBEX35, FTSEMIB | F40, ES35, IT40 | `^FCHI`, `^IBEX`, `FTSEMIB.MI` (cash) | TPO, vì Yahoo trả volume = 0 |
| HSCEI, HSTECH | CHINAH, HKTECH | `^HSCE`, `HSTECH.HK` (cash) | TPO, vì Yahoo trả volume = 0 |
| A50 | CHINA50 | ETF `2823.HK` (iShares FTSE A50, HKD) | volume thật của ETF |

Cột CFD theo tên mã của IC Markets. IC Markets không có CFD cho HSTECH, CSI300 và KOSPI; tên CFD của ba mã này chỉ để tham khảo cho broker khác.

Với mã cash, mức giá là của chỉ số cash (khớp với CFD cash hơn là futures). Profile tháng dùng nến 1h nên TPO tháng thô hơn TPO tuần (nến 30 phút). File futures trong `data/` luôn được ưu tiên và tính bằng volume.

**A50 qua ETF**: Yahoo không có nến intraday của chỉ số FTSE China A50 nên dùng ETF 2823.HK. Giá ETF chỉ bằng khoảng 1/900 chỉ số, nên mức giá phải quy đổi theo tỷ lệ chứ không cộng chênh lệch:
- Mặc định `levels_in = "etf"`: POC/VAH/VAL tính bằng HKD của ETF, kèm `poc_rel`, `vah_rel`, `val_rel` = mức / giá đóng cửa ETF. Mức CFD = `*_rel` × giá CHINA50 hiện tại.
- `--cfd A50=13050`: nhân toàn bộ nến ETF với 13050 / giá đóng cửa ETF, nên profile và ảnh ra thẳng đơn vị CFD (`levels_in = "cfd"`, hệ số ở `cfd_scale`).
- Tỷ lệ ETF/chỉ số trôi dần theo phí quỹ, cổ tức và tỷ giá CNY/HKD, nên profile tháng cũ lệch nhiều hơn profile tuần.

## Nến D1 và khoảng thời gian vùng giá trị

Để bản tin vẽ chung một chart nến + vùng giá trị + MFI, mỗi mục trong `levels_latest.json` → `symbols` có thêm (các trường cũ giữ nguyên):

```json
"week":  {..., "start": "2026-11-16", "end": "2026-11-20"},   // phiên đầu và phiên cuối của kỳ tham chiếu
"month": {..., "start": "2026-10-01", "end": "2026-10-30"},
"prev_week": {"period": "2026-11-09/2026-11-15", "start": "2026-11-09", "end": "2026-11-13",
              "poc": 7613.75, "vah": 7630.0, "val": 7517.5},   // tuần hoàn tất ngay trước week
"ohlc": {
  "timeframe": "D1",
  "source": "yfinance:ES=F D1 from 1h",
  "levels_in": "futures",                // luôn bằng levels_in của mục
  "bars": [{"d": "2026-11-27", "o": 7305.25, "h": 7320.5, "l": 7222.75, "c": 7316.5, "v": 702579}, ...]
}
```

- `start`/`end` là ngày giao dịch đầu và cuối thực có dữ liệu trong kỳ (không phải thứ Hai/Chủ nhật của lịch), cùng quy ước ngày với `bars[].d`, nên tô vùng giá trị từ `start` đến `end` là khớp nến. `prev_week` là `null` nếu chưa đủ 2 tuần hoàn tất. Với A50 (`levels_in = "etf"`), `prev_week` có thêm `*_rel` như `week`.
- **Nến dựng từ đúng dữ liệu của profile tháng** (nến 1h của cùng mã Yahoo, cùng giờ chuyển phiên `roll_hour`, cùng hệ số `cfd_scale` / `cfd_shift`), nên POC/VAH/VAL và nến cùng một trục giá, và `c` của nến cuối bằng `last_close_futures` khi phiên đó đã đóng cửa. Không dùng nến 1d của Yahoo: với futures CME, nến 1d theo phiên khác và lệch so với nến intraday (đo 11/2026: NQ lệch tới 148 điểm giá đóng cửa, 382 điểm giá cao). Vì vậy mọi mã đều ghi "D1 from 1h" trong `source` (CSI300 cũng vậy, như MFI). File `data/<MÃ>.csv` thì ghi "D1 from bars".
- Không dùng ETF proxy của MFI: nến của FDAX là `^GDAXI`, của HSI là `^HSI`... (giá chỉ số cash). Riêng A50 là giá ETF `2823.HK` bằng HKD, `source` ghi "(ETF price, HKD)"; nếu chạy `--cfd A50=...` thì nến đã nhân `cfd_scale`, `levels_in = "cfd"`.
- 60 phiên gần nhất, ngày tăng dần. Nến của phiên chưa đóng cửa bị bỏ (cùng giờ đóng cửa + 20 phút như MFI). Vì `last_close_futures` vẫn lấy giá của phiên đang chạy, trong giờ giao dịch nến cuối sẽ là phiên trước đó và hai số này khác nhau.
- Giá làm tròn 2 chữ số như POC/VAH/VAL. `v` là tổng volume các nến 1h, `null` nếu bằng 0 hoặc không có (các chỉ số cash dùng TPO).
- Lỗi dựng nến của một mã chỉ ghi `"ohlc": {"error": "..."}` cho mã đó. Mỗi nến được ghi trên một dòng để file gọn hơn (~250 KB thay vì ~350 KB).

## Nến H4 và chart H4

Mỗi mục trong `levels_latest.json` → `symbols` có thêm khối `ohlc_h4` (các trường cũ giữ nguyên), và mỗi mã có ảnh `levels/<MÃ>_h4.png`:

```json
"ohlc_h4": {
  "timeframe": "H4", "tz": "America/Chicago",
  "source": "yfinance:ES=F H4 from 1h",
  "levels_in": "futures",
  "bars": [{"t": "2026-11-26 17:00", "d": "2026-11-27", "o": 7290.0, "h": 7310.25, "l": 7285.5, "c": 7301.0, "v": 51234}, ...],
  "forming": {"t": "2026-11-27 09:00", "d": "2026-11-27", "o": 7301.0, "h": 7315.0, "l": 7298.25, "c": 7312.5, "v": 20345, "last": "2026-11-27 10:00"}
}
```

- Dựng từ đúng nến 1h của profile tháng và khối `ohlc` D1 (cùng mã, cùng `cfd_scale` / `cfd_shift`), nên gộp các nến H4 cùng `d` sẽ ra đúng nến D1.
- `t` là giờ bắt đầu nến theo giờ sàn (`tz`), `d` là ngày giao dịch (cùng quy ước với `ohlc.bars[].d` và `week.start`/`end`). Nến 4 giờ được neo theo giờ chuyển phiên `roll_hour`: CME 17:00, 21:00, 01:00, 05:00, 09:00, 13:00 CT; chỉ số châu Âu (roll 0) 08:00, 12:00, 16:00.
- 120 nến gần nhất (khoảng 4 tuần với futures CME, 8 tuần với chỉ số cash châu Âu). Nến chưa xong không nằm trong `bars`: nến xong khi đủ 4 giờ, hoặc với nến chứa giờ đóng cửa thì sau giờ đóng cửa + 20 phút.
- `forming`: nến H4 đang chạy (nếu có), tính tới nến 1h mới nhất mà Yahoo trả về lúc workflow chạy; `last` là giờ bắt đầu nến 1h đó (giờ sàn). `null` khi mọi nến đã xong (cuối tuần, sau giờ đóng cửa). Chỉ để vẽ: MFI H4 và phân kỳ vẫn chỉ tính trên nến đã xong nên không bị vẽ lại.
- Ảnh `<MÃ>_h4.png`: nến H4, vùng giá trị (VAL–VAH) và POC của từng tuần tô trên đúng các nến của tuần đó (tuần đang hình thành tô gạch chéo, POC chấm), POC/VAH/VAL của tuần tham chiếu (`week`) kéo sang mép phải có nhãn. Panel giữa là volume H4: volume của chính nến H4 (futures, KOSPI, CSI300, A50); với chỉ số cash không có volume (FDAX, HSI…) là volume của ETF proxy dùng cho MFI, tiêu đề panel ghi rõ nguồn. Panel dưới là MFI(14) H4 (khối `mfi_h4`), có đường nối hai điểm swing nếu có phân kỳ. Nến đang chạy (`forming`) vẽ ở mép phải, thân nhạt viền nét đứt, nhãn "đang chạy (1h cuối HH:MM)"; giá ở mép phải là giá đóng tạm của nến này. Nến này không có điểm MFI.
- Lỗi của một mã chỉ ghi `"ohlc_h4": {"error": "..."}`; lỗi vẽ ảnh ghi vào `ohlc_h4.error` nhưng vẫn giữ nến.

### MFI(14) khung H4

Khối `mfi_h4` có cùng cấu trúc với khối `mfi` D1 (xem mục dưới), thêm `last_time` và trường `t` trong `series`:

```json
"mfi_h4": {
  "period": 14, "timeframe": "H4",
  "source": "yfinance:EXS1.DE H4 from 1h (ETF proxy)",
  "last_date": "2026-11-27", "last_time": "2026-11-27 16:00",
  "value": 40.6, "prev": 39.3, "zone": "neutral", "cross": null,
  "divergence": "bullish",
  "divergence_method": "confirmed_swing",
  "divergence_points": [{"t": "2026-11-20 16:00", "d": "2026-11-20", "mfi": 0.2, "c": 60.12, "v": 87311, "p": 60.05, "confirm_d": "2026-11-23", "confirm_t": "2026-11-23 12:00"},
                        {"t": "2026-11-25 16:00", "d": "2026-11-25", "mfi": 4.1, "c": 59.74, "v": 551974, "p": 59.66, "confirm_d": "2026-11-26", "confirm_t": "2026-11-26 08:00"}],
  "series": [{"t": "2026-11-27 16:00", "d": "2026-11-27", "mfi": 40.6, "c": 209.6, "v": 10814}, ...],   // 120 nến H4
  "error": null
}
```

- Cùng nguồn volume với MFI D1 (bảng bên dưới): futures/cash có volume dùng chính mã đó, chỉ số cash không có volume dùng ETF proxy. Nến H4 gộp từ nến 1h của mã nguồn, theo múi giờ và giờ chuyển phiên của mã chính, nên `t` trùng với `ohlc_h4.bars[].t` (khác nhau nếu ETF proxy thiếu nến, hoặc với `FEZ` niêm yết ở New York).
- Với mã proxy, `c` và `p` là giá ETF, không phải giá chỉ số; đỉnh/đáy và phân kỳ cũng xét trên nến OHLC của ETF. Trên ảnh, đường phân kỳ ở panel giá được vẽ qua râu của nến chỉ số có cùng `t` (râu dưới với phân kỳ tăng, râu trên với phân kỳ giảm), và một tam giác nhỏ đánh dấu nến xác nhận (`confirm_t`).
- Bỏ nến H4 chưa xong (như `ohlc_h4`). Mã bị loại (thử mã kế tiếp) nếu còn dưới 134 nến H4 đã xong, hoặc hơn 20% trong 120 nến H4 gần nhất có volume 0/NaN.
- Phân kỳ, vùng, cắt mốc: cùng quy tắc với MFI D1; phân kỳ xét trên 40 nến H4 gần nhất (`DIV_WINDOW_H4`). Mỗi điểm phân kỳ có thêm `confirm_t` (giờ của nến xác nhận).

## MFI(14) khung D1

Mỗi mục trong `levels_latest.json` → `symbols` có thêm khối `mfi` (các trường cũ giữ nguyên). Lỗi MFI của một mã chỉ ghi vào `mfi.error` của mã đó, không làm hỏng file.

```json
"mfi": {
  "period": 14, "timeframe": "D1",
  "source": "yfinance:2800.HK (ETF proxy)",
  "last_date": "2026-11-27",          // ngày của điểm MFI cuối (nến đã đóng cửa)
  "value": 32.4, "prev": 31.6,
  "zone": "neutral",                   // overbought > 80, oversold < 20, còn lại neutral
  "cross": null,                       // above_80/below_80/above_20/below_20/above_50/below_50 ở phiên cuối
  "divergence": null,                  // bearish / bullish trong 30 phiên gần nhất (đỉnh/đáy xác nhận bằng nến)
  "divergence_points": null,           // [P1, P2]: phần tử series của hai nến swing + "p" (giá râu) + "confirm_d" (ngày nến xác nhận); null nếu không có
  "divergence_method": "confirmed_swing",
  "series": [{"d": "2026-11-27", "mfi": 32.4, "c": 22.84, "v": 562930083}, ...],   // 60 phiên, c / v = giá đóng cửa / volume của mã tính MFI
  "error": null
}
```

**Cách tính** (`amt_profile/mfi.py`):
- TP = (High + Low + Close) / 3, raw money flow = TP × Volume. Flow dương nếu TP > TP phiên trước, âm nếu nhỏ hơn, bằng nhau thì bỏ qua.
- MFI = 100 − 100 / (1 + Σflow dương 14 phiên / Σflow âm 14 phiên). Σâm = 0 → 100; cả hai = 0 → `null`.
- Tải 1 năm nến D1 (~250 phiên). Nến hôm nay bị bỏ nếu phiên của sàn niêm yết mã đó chưa đóng cửa (giờ đóng cửa + 20 phút, theo giờ địa phương của sàn); nến có ngày lớn hơn ngày địa phương (futures CME sau 17:00 CT) cũng bị bỏ.
- `cross`: so MFI phiên cuối với phiên trước. Nếu cắt nhiều mốc trong một phiên, ghi mốc gần giá trị mới nhất (đi lên: mốc cao nhất bị cắt; đi xuống: mốc thấp nhất).
- Giá trị MFI làm tròn 1 chữ số, giá `c` làm tròn 2 chữ số. `v` là volume của mã tính MFI (`null` nếu 0/NaN).

**Nguồn volume**: MFI bắt buộc phải có volume, OHLC và volume luôn lấy từ CÙNG một mã.

| Mã | kind | Nguồn MFI (thử theo thứ tự) | Ghi chú |
|---|---|---|---|
| ES, NQ, YM, RTY, NKD | volume | `ES=F`, `NQ=F`, `YM=F`, `RTY=F`, `NKD=F` | futures CME, đúng dữ liệu đang dùng |
| KOSPI | volume | `^KS11` | cash có volume |
| CSI300 | volume | `000300.SS` | Yahoo chỉ trả 1 nến D1 cho mã này, nên D1 được gộp từ nến 1h của chính `000300.SS` (`source` ghi "D1 from 1h") |
| A50 | volume | `2823.HK` | ETF, giá HKD |
| HSI | tpo | `2800.HK` (Tracker Fund) | ETF proxy |
| HSCEI | tpo | `2828.HK` | ETF proxy |
| HSTECH | tpo | `3033.HK`, `3032.HK`, `3067.HK` | ETF proxy |
| SPI | tpo | `STW.AX`, `IOZ.AX` | ETF proxy |
| FDAX | tpo | `EXS1.DE`, `DBXD.DE` | ETF proxy (Xetra) |
| FESX | tpo | `EXW1.DE`, `FEZ` | ETF proxy |
| Z | tpo | `ISF.L`, `VUKE.L` | ETF proxy (ISF.L giá bằng pence) |
| CAC40 | tpo | `CAC.PA`, `C40.PA` | ETF proxy |
| IBEX35 | tpo | `BBVAI.MC`, `LYXIB.MC` | ETF proxy |
| FTSEMIB | tpo | `ETFMIB.MI`, `IMIB.MI` | ETF proxy |

Một mã bị loại (thử mã kế tiếp, hết mã thì `value = null` kèm `error`) nếu trong 120 phiên gần nhất volume toàn 0/NaN, hoặc số phiên volume 0/NaN cộng số ngày thường bị thiếu hẳn vượt 20%, hoặc còn dưới 74 phiên đã đóng cửa. Nếu nến 1d của một mã không đạt, module thử gộp D1 từ nến 1h của cùng mã. Đã kiểm tra 11/2026: `2833.HK` (volume = 0) và `3040.HK` (54% phiên thiếu volume) bị loại. File `data/<MÃ>.csv` nếu có thì được dùng cho MFI giống như cho profile.

Với mã proxy, MFI phản ánh dòng tiền vào ETF chứ không phải futures; `series[].c` là giá ETF, không phải giá chỉ số. MFI của futures (ES=F) và của chỉ số cash/ETF (^GSPC, SPY) có thể khác nhau đáng kể vì trọng số volume khác nhau.

**Divergence** (`divergence_method: "confirmed_swing"`): tính trên N nến cuối của `series`, N = 30 với D1 (`DIV_WINDOW_D1`), 40 với H4 (`DIV_WINDOW_H4`). Đỉnh/đáy lấy trên nến OHLC của chính mã tính MFI (futures, cash, ETF hoặc ETF proxy).
- **Đáy xác nhận**: nến ứng viên là nến có low thấp nhất kể từ đỉnh xác nhận gần nhất (hoặc từ đầu cửa sổ). Đáy được xác nhận khi một nến sau đó **đóng cửa trên high** của nến tạo đáy. Giá của đáy là low (râu dưới).
- **Đỉnh xác nhận**: đối xứng, nến có high cao nhất kể từ đáy xác nhận gần nhất, được xác nhận khi một nến sau đó **đóng cửa dưới low** của nến tạo đỉnh. Giá của đỉnh là high (râu trên).
- Đỉnh và đáy luân phiên: sau một đáy chỉ tìm đỉnh (trong các nến sau đáy), sau một đỉnh chỉ tìm đáy. Đầu cửa sổ theo dõi cả hai, cái nào xác nhận trước thì lấy. Low/high bằng nhau thì giữ nến trước. Ứng viên chưa có nến xác nhận thì không được dùng, nên một nến hồi đóng cửa dưới high của nến đáy không tạo đáy và nhịp giảm vẫn tiếp tục.
- **bullish**: hai đáy xác nhận gần nhất có MFI (không null) tại nến tạo đáy, low(P2) < low(P1) và MFI(P2) > MFI(P1). **bearish**: hai đỉnh xác nhận gần nhất, high(P2) > high(P1) và MFI(P2) < MFI(P1).
- Có cả hai thì lấy loại có nến xác nhận của P2 gần hiện tại hơn; không có thì `null`.
- `divergence_points` = [P1, P2]: mỗi điểm là bản sao phần tử `series` của nến tạo swing (`d`, `t` với H4, `mfi`, `c`, `v`), thêm `p` (giá râu của swing, 2 chữ số), `confirm_d` và với H4 thêm `confirm_t` (thời điểm nến xác nhận). `series` không chứa high/low để file gọn.
- Hàm Python: `divergence_points(o, h, l, c, mfi, window)` trả `(kind, p1, p2, c1, c2)` (chỉ số nến swing và nến xác nhận, tính trên toàn bộ input); `divergence(...)` trả `kind`; `confirmed_swings(h, l, c)` trả danh sách `(kind, p, conf)`.

Ảnh `levels/<MÃ>_mfi.png`: panel trên là giá đóng cửa 60 phiên của mã tính MFI, panel dưới là MFI với đường 20/50/80, vùng trên 80 và dưới 20 tô nhạt. Nếu có phân kỳ, P1–P2 được nối trên cả hai panel (đỏ: phân kỳ giảm, xanh: phân kỳ tăng); ở panel giá điểm nằm ở giá râu `p`, tam giác nhỏ đánh dấu nến xác nhận.

## Dùng trong code

```python
from amt_profile import (load_csv, preset, profiles_by_period, daily_bars,
                         summary, amt_features, composite_profile)

p = preset("FDAX")                              # tick, tz, roll_hour, rth, CFD tương ứng
bars = load_csv("fdax_1m.csv", tz="Europe/Berlin")

weekly  = profiles_by_period(bars, by="week",  tick=p["tick"], tz=p["tz"], roll_hour=p["roll_hour"])
monthly = profiles_by_period(bars, by="month", tick=p["tick"], tz=p["tz"], roll_hour=p["roll_hour"])
daily   = daily_bars(bars, p["tz"], p["roll_hour"])

ref = [w for w in weekly if w.complete][-1]
print(ref.poc, ref.vah, ref.val, ref.meta["shape"], ref.meta["migration"],
      ref.meta["high_quality"], ref.meta["low_quality"], ref.meta["hvn"], ref.meta["lvn"])

snap  = summary(weekly, daily)                 # vị trí giá, chấp nhận, failed auction hôm nay
feats = amt_features(daily, weekly, monthly)   # DataFrame feature theo ngày

# Một profile cho vùng cân bằng tùy chọn (ví dụ từ đáy 8/10 đến nay)
bal = composite_profile(bars, start="2026-10-08", end=None, tick=p["tick"])

# Dịch mức giá futures sang CFD
cfd_ref = ref.shifted(25010 - daily["close"].iloc[-1])
```

### Các feature của `amt_features`

Tiền tố `w_` là so với **tuần trước**, `m_` là so với **tháng trước**. Cả hai chỉ dùng kỳ đã hoàn tất.

| cột | ý nghĩa |
|---|---|
| `pos` | +1 trên vùng giá trị, 0 trong, −1 dưới |
| `d_poc_atr`, `d_vah_atr`, `d_val_atr` | khoảng cách từ giá đóng cửa tới POC/VAH/VAL, tính theo ATR(14) |
| `va_width_atr` | độ rộng vùng giá trị theo ATR (hẹp = đang tích lũy cân bằng) |
| `migration` | giá trị kỳ tham chiếu dịch chuyển so với kỳ trước nó: −2…+2 |
| `outside_run` | số phiên đóng cửa liên tiếp ngoài vùng giá trị (+ phía trên, − phía dưới) |
| `accepted` | 1 nếu outside_run ≥ 2 (giá mới đã được chấp nhận) |
| `failed` | +1 failed auction dưới VAL (tín hiệu tăng), −1 trên VAH (tín hiệu giảm) |
| `shape`, `hiq`, `loq` | hình dạng profile, chất lượng đỉnh/đáy (poor=1, excess=−1) |

Gợi ý dùng: đưa `w_failed`, `w_pos`, `w_accepted`, `w_d_poc_atr`, `m_migration` vào meta-model của chiến lược false breakout fade. Đưa `w_migration`, `m_migration` và `va_width_atr` vào regime classifier để phân biệt cân bằng với mất cân bằng.

## Nguồn dữ liệu và cảnh báo

- **Dùng volume của futures, không dùng của CFD.** Volume của CFD trên MT5 (`tick_volume`) chỉ đếm số lần giá thay đổi, không phải số hợp đồng. Dùng nó cho TPO thì được, cho volume profile thì chỉ ước lượng thô. Cách nên làm: tính vùng giá trị từ futures (FDAX, NQ, ES, NKD...), rồi dịch mức giá sang CFD bằng `--cfd-price` hoặc `Profile.shifted(basis)`. Basis thay đổi theo cổ tức, lãi suất và kỳ đáo hạn, nên tính lại mỗi lần chạy và lấy hai giá ở cùng một thời điểm.
- **Yahoo (`=F`) là hợp đồng gần nhất nối liền, không điều chỉnh.** Ngày chuyển kỳ hạn sẽ có khoảng nhảy giá. Profile của tuần có ngày chuyển kỳ hạn nên xem với dè dặt.
- **Giới hạn lịch sử của yfinance:** nến 1m khoảng 7 ngày, 5m/15m/30m khoảng 60 ngày, 1h khoảng 730 ngày. Profile tuần nên dùng 30m hoặc mịn hơn, profile tháng dùng 1h.
- **Ticker chỉ số của Yahoo** (^GDAXI, ^N225…) thường có volume bằng 0 hoặc lúc có lúc không. Module báo lỗi nếu không có volume.
- **Futures châu Âu và châu Á** (FDAX, FESX, HSI, SPI, A50) không có trên Yahoo. Hãy xuất dữ liệu từ nguồn bạn có (Bookmap, Rithmic, CQG, IB, broker) ra CSV hoặc Parquet với các cột `time, open, high, low, close, volume`, hoặc `time, price, size` cho tick.
- **Bước giá (tick)** của HSI, SPI và A50 để trống trong preset và được tự suy ra từ dữ liệu. Nên kiểm tra lại với đặc tả của sàn rồi truyền vào `--tick`.

## Quy ước và thuật toán

- **Lưới giá chung:** hàng thứ i chứa các giá trong khoảng `[i·row, (i+1)·row)`. Mọi kỳ dùng chung một lưới nên các mức giá so sánh được với nhau. Nếu không truyền `--row-size`, module tự chọn kích thước "đẹp" (bội số của tick) sao cho được khoảng 120 hàng theo biên độ trung vị của mỗi kỳ.
- **Phân bổ volume của một nến:** mặc định chia đều từ low tới high (`method="uniform"`). Ngoài ra có thể dồn hết vào giá đóng cửa (`close`) hoặc vào giá điển hình (`typical`). Dữ liệu tick thì chính xác tuyệt đối.
- **POC** là hàng có nhiều volume nhất. Nếu bằng nhau, chọn hàng gần giữa biên độ nhất.
- **Vùng giá trị (CBOT):** bắt đầu từ POC, mỗi bước so sánh tổng 2 hàng phía trên với 2 hàng phía dưới, cộng phía lớn hơn vào (bằng nhau thì chọn phía trên), lặp lại cho tới khi đủ 70%.
- **Chất lượng đỉnh/đáy** được đánh giá bằng TPO 30 phút, kể cả khi profile chính là volume. Đáy hoặc đỉnh bị chạm bởi từ 2 kỳ TPO trở lên (phẳng) là `poor`. Có đuôi từ 2 hàng trở lên chỉ có 1 TPO là `excess`.
- **Giờ chuyển phiên (`roll_hour`):** với CME là 17 giờ Chicago (nến Chủ nhật 18:00 tính cho thứ Hai), với Eurex là 0. Tuần tính từ thứ Hai đến Chủ nhật.
- **Kỳ cuối cùng** luôn được đánh dấu là đang hình thành, trừ khi dùng `--last-complete`.

## Giới hạn cần biết

- Volume profile dựng từ nến OHLC là xấp xỉ: nến càng mịn càng chính xác, dữ liệu tick là chuẩn nhất.
- Hình dạng profile và HVN/LVN là quy tắc kinh nghiệm để mô tả, không phải tín hiệu đã được kiểm chứng. Nên backtest các feature trong hệ thống của bạn trước khi dùng để lọc lệnh.
- Con số "80%" của quy tắc 80% trong Market Profile không được đưa vào module vì chưa thấy kiểm chứng độc lập.

## Cấu trúc

```
amt_profile/
  profile.py   phân bổ volume, POC, vùng giá trị, HVN/LVN, hình dạng, chất lượng cực trị, TPO
  periods.py   ngày giao dịch theo múi giờ và giờ chuyển phiên, profile theo kỳ, nến ngày, profile tùy chọn
  signals.py   vị trí, dịch chuyển giá trị, cân bằng, chấp nhận, failed auction, tóm tắt, feature ML
  data.py      preset hợp đồng, đọc CSV/Parquet, yfinance, MT5, basis
  mfi.py       MFI(14) D1 và H4, vùng/cắt mốc/phân kỳ, bảng nguồn volume proxy
  ohlc.py      khối nến D1 (ohlc) và H4 (ohlc_h4) cùng dữ liệu với profile, kiểm tra tính hợp lệ
  plot.py      vẽ profile cạnh nhau, ảnh MFI và chart nến H4 bằng matplotlib
  cli.py       dòng lệnh (python -m amt_profile)
examples/build_features.py   ví dụ ghép feature vào tín hiệu
tests/                       59 test với dữ liệu tổng hợp
```
