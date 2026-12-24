"""Optional Selenium-based Naver login cookie collector (NID_AUT, NID_SES)."""

from __future__ import annotations

import contextlib
from typing import Callable, Dict, Iterable, List
from urllib.parse import urlparse

from chzzk_script_maker.config_store import AUTH_COOKIE_NAMES, sanitize_cookie

NAVER_LOGIN_URL = "https://nid.naver.com/nidlogin.login"
ALLOWED_DOMAINS = ("naver.com",)

BROWSER_LOGIN_OPTIONS = {
    "1": ("chrome", "Chrome"),
    "2": ("edge", "Microsoft Edge"),
    "3": ("firefox", "Firefox"),
}


def _domain_matches(domain: str, allowed_domains: Iterable[str] = ALLOWED_DOMAINS) -> bool:
    cleaned = str(domain or "").lstrip(".").lower()
    return any(cleaned == root or cleaned.endswith("." + root) for root in allowed_domains)


def extract_naver_cookies(cookies: List[dict]) -> Dict[str, str]:
    result: Dict[str, str] = {}
    for cookie in cookies:
        if not isinstance(cookie, dict):
            continue
        if not _domain_matches(cookie.get("domain", "")):
            continue
        name = cookie.get("name")
        if name in AUTH_COOKIE_NAMES and cookie.get("value"):
            result[name] = sanitize_cookie(cookie["value"])
    return result


def read_auth_cookies(driver) -> Dict[str, str]:
    from selenium.common.exceptions import NoSuchWindowException, WebDriverException

    browser_name = str(getattr(driver, "capabilities", {}).get("browserName", "")).lower()
    if browser_name in {"chrome", "chromium", "msedge", "microsoftedge"} and callable(
        getattr(driver, "execute_cdp_cmd", None)
    ):
        with contextlib.suppress(WebDriverException):
            cdp_cookies = driver.execute_cdp_cmd("Storage.getCookies", {}).get("cookies", [])
            extracted = extract_naver_cookies(cdp_cookies)
            if all(extracted.get(name) for name in AUTH_COOKIE_NAMES):
                return extracted

    collected: Dict[str, str] = {}
    handles = driver.window_handles
    if not handles:
        raise NoSuchWindowException()
    original = None
    with contextlib.suppress(NoSuchWindowException):
        original = driver.current_window_handle
    for handle in handles:
        try:
            driver.switch_to.window(handle)
            driver.switch_to.default_content()
            host = urlparse(driver.current_url).hostname or ""
            if _domain_matches(host):
                collected.update(extract_naver_cookies(driver.get_cookies()))
        except NoSuchWindowException:
            continue
    if original is not None:
        with contextlib.suppress(NoSuchWindowException):
            driver.switch_to.window(original)
    return collected


def collect_naver_cookies_via_browser(
    browser: str,
    wait_for_login: Callable[[object], None],
) -> Dict[str, str]:
    """Launch a visible browser for manual Naver sign-in and extract NID_AUT/NID_SES."""
    from selenium import webdriver

    browser_key = (browser or "chrome").strip().lower()
    if browser_key == "chrome":
        driver = webdriver.Chrome()
    elif browser_key == "edge":
        driver = webdriver.Edge()
    elif browser_key == "firefox":
        driver = webdriver.Firefox()
    else:
        raise ValueError(f"Unsupported browser: {browser}")

    try:
        driver.get(NAVER_LOGIN_URL)
        wait_for_login(driver)
        return read_auth_cookies(driver)
    finally:
        with contextlib.suppress(Exception):
            driver.quit()
