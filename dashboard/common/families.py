"""Tên tiếng Việt của 33 ngành hàng, dùng chung cho các trang."""

NAMES = {
    "AUTOMOTIVE": "Đồ dùng ô tô",
    "BABY CARE": "Đồ em bé",
    "BEAUTY": "Làm đẹp",
    "BEVERAGES": "Đồ uống",
    "BOOKS": "Sách",
    "BREAD/BAKERY": "Bánh mì",
    "CELEBRATION": "Đồ tiệc",
    "CLEANING": "Đồ vệ sinh nhà cửa",
    "DAIRY": "Sữa",
    "DELI": "Đồ ăn chế biến sẵn",
    "EGGS": "Trứng",
    "FROZEN FOODS": "Đồ đông lạnh",
    "GROCERY I": "Tạp hóa khô",
    "GROCERY II": "Tạp hóa khác",
    "HARDWARE": "Dụng cụ kim khí",
    "HOME AND KITCHEN I": "Nhà bếp 1",
    "HOME AND KITCHEN II": "Nhà bếp 2",
    "HOME APPLIANCES": "Đồ gia dụng",
    "HOME CARE": "Chăm sóc nhà cửa",
    "LADIESWEAR": "Quần áo nữ",
    "LAWN AND GARDEN": "Sân vườn",
    "LINGERIE": "Đồ lót",
    "LIQUOR,WINE,BEER": "Rượu bia",
    "MAGAZINES": "Tạp chí",
    "MEATS": "Thịt tươi",
    "PERSONAL CARE": "Chăm sóc cá nhân",
    "PET SUPPLIES": "Đồ thú cưng",
    "PLAYERS AND ELECTRONICS": "Đồ điện tử",
    "POULTRY": "Thịt gia cầm",
    "PREPARED FOODS": "Món nấu sẵn",
    "PRODUCE": "Rau củ quả",
    "SCHOOL AND OFFICE SUPPLIES": "Đồ dùng học tập và văn phòng",
    "SEAFOOD": "Hải sản",
}


def with_code(code):
    """Tên tiếng Việt kèm mã gốc trong dữ liệu."""
    code = str(code)
    return f"{NAMES[code]} ({code})" if code in NAMES else code
