"""Kiểm tra kết nối OpenAQ bằng API key cục bộ. Không ghi key ra Terminal."""
def main():
    from config.settings import OPENAQ_API_KEY, OPENAQ_BASE_URL
    import requests
    if not OPENAQ_API_KEY:
        raise RuntimeError("Thiếu OPENAQ_API_KEY trong .env")
    r=requests.get(OPENAQ_BASE_URL+"/locations",headers={"X-API-Key":OPENAQ_API_KEY},
                   params={"limit":1},timeout=30)
    print("HTTP Status:",r.status_code)
    r.raise_for_status()
    print("Kết nối OpenAQ thành công!")
if __name__=="__main__":
    main()
