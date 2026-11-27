import sys


class FatiguePredictionException(Exception):
    def __init__(self, error_message, error_details: sys):
        super().__init__(str(error_message))
        self.error_message = error_message
        _, _, exc_tb = error_details.exc_info()
        # sys.exc_info() returns (type, value, traceback)

        self.lineno = exc_tb.tb_lineno if exc_tb else -1  # line no where error occured
        # retrieves file path of python script
        self.file_name = exc_tb.tb_frame.f_code.co_filename if exc_tb else "<unknown>"

    def __str__(self):
        return "Error occured in Python Script [{0}] line number [{1}] error message [{2}]".format(
            self.file_name, self.lineno, str(self.error_message)
        )
