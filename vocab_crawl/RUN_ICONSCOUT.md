# Huong dan chay nhanh (Iconscout + illustration)

Script mac dinh: `vocab_crawl/download_vocab_images.py`  
Da cau hinh chi lay tu **Iconscout** va bat buoc tag `illustration`.

## 1) Cai thu vien

```bash
pip install -r vocab_crawl/requirements.txt
```

## 2) Kiem tra key trong `.env`

Can co 2 bien:

```env
ICONSCOUT_API_KEY=your_key
ICONSCOUT_CLIENT_ID=your_client_id
```

## 3) Chay test nhanh (limit)

- Chay 20 tu dau tien:

```bash
python vocab_crawl/download_vocab_images.py --out assets/test --limit 20
```

- Chay dry-run (chi map, khong ghi anh):

```bash
python vocab_crawl/download_vocab_images.py --out assets/test --limit 20 --dry-run
```

## 4) Chay full toan bo tu

```bash
python vocab_crawl/download_vocab_images.py --out assets/test
```

## 5) Chay voi AI local (khong cloud API)

- Limit + AI:

```bash
python vocab_crawl/download_vocab_images.py --out assets/test --limit 20 --ai-score --ai-topk 5
```

- Full + AI:

```bash
python vocab_crawl/download_vocab_images.py --out assets/test --ai-score --ai-topk 5
```

## 6) Output

- Anh PNG: `assets/test/*.png`
- Bao cao: `assets/test/_vocab_download_report.json`

## 7) Go background test folder (HQ)

- Muc tieu test: input `assets/test` -> output `assets/testRemovebg`
- Mac dinh script test se chay `--limit 20` truoc
- Co che moi da them quality gate + fallback model de giam nguy co mat chu the:
  - Primary: `isnet-general-use`
  - Secondary fallback: `birefnet-general`
  - Neu ca 2 fail quality gate -> giu anh goc (khong de mat du lieu)
  - Da them bao ve "mat mau ben trong nhan vat": tu dong fill internal holes va giu cac component quan trong (`--preserve-entity`, mac dinh bat)

```bash
python vocab_crawl/run_removebg_test.py
```

- Neu muon doi so luong anh:

```bash
python vocab_crawl/run_removebg_test.py --limit 20
```

- Neu can nhanh hon de benchmark:

```bash
python vocab_crawl/run_removebg_test.py --limit 20 --no-alpha-matting
```

- Tuy chon model:

```bash
python vocab_crawl/run_removebg_test.py --limit 20 --model isnet-general-use
```

- Sau khi chay xong, anh da remove background nam tai: `assets/testRemovebg/*.png`
- Report chi tiet (anh nao dung primary/secondary/fallback): `assets/testRemovebg/_removebg_report.jsonl`

- Neu muon tat bao ve internal holes (khong khuyen nghi):

```bash
python vocab_crawl/run_removebg_test.py --limit 20 --no-preserve-entity
```
