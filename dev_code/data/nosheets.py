"""No-op replacements for the Google Sheets helpers used by the data scripts."""


def get_gsheets_connector(*args, **kwargs):
    return None


def pd_to_gsheets(*args, **kwargs):
    print("Google Sheets output skipped")
    return None
