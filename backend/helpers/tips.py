"""Tips for the model: what the definitions of the tools don't say, for each service.

A service without a tip works too. These tips are for the mock accounts, so other accounts need their own.
"""

TIPS = {
    "gmail": (
        "GMAIL_FETCH_EMAILS only shows 1 email unless you set max_results, so take 10. Its query knows words, from:, "
        "to:, subject:, in:sent and label:UNREAD, but not is:unread. GMAIL_DELETE_MESSAGE deletes for good, "
        "GMAIL_MOVE_TO_TRASH doesn't."
    ),
    "googledrive": (
        "Always set includeItemsFromAllDrives=true, or everything in shared drives is missing. A query is a word, or "
        "name contains 'budget'."
    ),
    "googlecalendar": (
        "The user has several calendars, see GOOGLECALENDAR_LIST_CALENDARS. Look in all of them at once. The query "
        "of GOOGLECALENDAR_FIND_EVENT must be in the title, so leave out words like meeting. A change needs the "
        "calendar in which you found the event."
    ),
    "slack": (
        "What users call a channel can also be a private channel or a group chat. slack_list_conversations shows "
        "them all. slack_send_message needs an ID from there, also for a direct message."
    ),
    "linear": (
        "Teams, people and states can be given by name. A project has no list of members: everyone on a project "
        "means its team, which linear_list_users shows."
    ),
    "github": (
        "The searches only know plain words, not org:, user: or is:. github_search_issues with an empty query shows "
        "the issues of all repositories."
    ),
}
