from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import hashlib
from pathlib import Path
import urllib.request
from zoneinfo import ZoneInfo

from bs4 import BeautifulSoup

from evidence_v9_common import save


ROOT = Path(__file__).resolve().parents[1]
STATE = ROOT / 'research/bottleneck_audit_20261130/sources'
SOURCES = [
    ('fake_or_jpeg', 'https://arxiv.org/abs/2403.17608'),
    ('fake_or_jpeg_publisher', 'https://link.springer.com/chapter/10.1007/978-3-031-92089-9_6'),
    ('b_free', 'https://openaccess.thecvf.com/content/CVPR2025/html/Guillaro_A_Bias-Free_Training_Paradigm_for_More_General_AI-generated_Image_Detection_CVPR_2025_paper.html'),
    ('community_forensics', 'https://openaccess.thecvf.com/content/CVPR2025/html/Park_Community_Forensics_Using_Thousands_of_Generators_to_Train_Fake_Image_CVPR_2025_paper.html'),
    ('real_world_evaluation', 'https://openaccess.thecvf.com/content/ICCV2025/html/Li_Bridging_the_Gap_Between_Ideal_and_Real-world_Evaluation_Benchmarking_AI-Generated_ICCV_2025_paper.html'),
    ('aligned_datasets', 'https://arxiv.org/abs/2410.11835'),
    ('color_distribution', 'https://openaccess.thecvf.com/content/CVPR2025/html/Jia_Secret_Lies_in_Color_Enhancing_AI-Generated_Images_Detection_with_Color_CVPR_2025_paper.html'),
    ('current_official_dataset', 'https://huggingface.co/api/datasets/emiliiia/ai_detection')]


def retrieve(entry):
    name, url = entry
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({'https': 'http://127.0.0.1:7897'}))
    try:
        request = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
        response = opener.open(request, timeout=30)
        data = response.read()
        text = data.decode('utf-8', errors='replace')
        soup = BeautifulSoup(text, 'html.parser')
        result = {'name': name, 'url': url, 'status': response.status,
                  'retrieved_at': datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
                  'response_sha256': hashlib.sha256(data).hexdigest(), 'bytes': len(data),
                  'title': soup.title.get_text(' ', strip=True) if soup.title else None,
                  'text': soup.get_text(' ', strip=True), 'proxy': 'http://127.0.0.1:7897',
                  'used_for': 'Literature and metadata review only; no image or weight download'}
    except Exception as error:
        result = {'name': name, 'url': url, 'error': repr(error)}
    save(STATE / f'{name}.json', result)
    return {key: value for key, value in result.items() if key != 'text'}


def main():
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(retrieve, SOURCES))
    save(STATE / 'retrieval_manifest.json', {'sources': results,
         'external_training_data_downloaded': False, 'pretrained_weights_downloaded': False,
         'search_limitations': ['Google HTTP search returned redirect shell', 'DuckDuckGo returned challenge',
                                'Used primary CVF, publisher and arXiv pages instead',
                                'Kaggle overview/API returned404; current scoring subset not independently verified']})
    print(f'Literature receipts: {len(results)}', flush=True)


if __name__ == '__main__':
    main()
