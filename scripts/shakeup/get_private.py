"""Private ranking of a finished competition, page by page. get_private.py slug outfile"""
import sys, time, json
from kaggle.api.kaggle_api_extended import KaggleApi
from kagglesdk.competitions.types.competition_api_service import ApiGetLeaderboardRequest
slug, out = sys.argv[1:3]; api = KaggleApi(); api.authenticate(); rows, token, pages, t0 = [], None, 0, time.time()
with api.build_kaggle_client() as k:
    while True:
        r = ApiGetLeaderboardRequest(); r.competition_name = slug; r.page_size = 1000
        if token: r.page_token = token
        for attempt in range(6):
            try: a = k.competitions.competition_api_client.get_leaderboard(r); break
            except Exception as e: print(slug, "retry", type(e).__name__, str(e)[:80], flush=True); time.sleep(4 + 4 * attempt)
        else: break
        s = a.submissions or []; rows += [(x.team_id, x.team_name, x.score) for x in s]; token, pages = a.next_page_token, pages + 1
        if not token or not s or time.time() - t0 > 75: break
        time.sleep(.3)
json.dump(rows, open(out, "w")); print(slug, len(rows), "teams,", pages, "pages,", round(time.time() - t0), "s |", rows[:2], rows[-1:], "| complete:", not token, flush=True)
